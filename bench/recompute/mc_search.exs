# The measured search on one model: one setting, no tuning.
# Usage: mix run mc_search.exs MODEL LAYERS WIDTH BATCH
# Env: BENCH_CLIENT (host|cuda), MAX_MEASURED (default 8)
Code.require_file("mc_models.exs", __DIR__)

[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
max_measured = String.to_integer(System.get_env("MAX_MEASURED", "8"))
runs = if client == :host, do: 5, else: 15
Nx.default_backend({EXLA.Backend, client: client})

rand = fn shape, seed, scale ->
  Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0)
end

{layer, params, x} =
  case model do
    "relu" -> {&Models.dense_relu/3, %{w: rand.({layers, width, width}, 1, 0.03)}, rand.({batch, width}, 2, 1.0)}
    "gelu" -> {&Models.dense_gelu/3, %{w: rand.({layers, width, width}, 1, 0.03)}, rand.({batch, width}, 2, 1.0)}
    "encoder" ->
      w = fn seed, a, b -> rand.({layers, a, b}, seed, 0.03) end
      p = %{q: w.(1, width, width), k: w.(2, width, width), v: w.(3, width, width), o: w.(4, width, width),
            up: w.(5, width, 4 * width), down: w.(6, 4 * width, width)}
      {&Models.encoder/3, p, rand.({batch, 128, width}, 7, 1.0)}
  end

mb = &Float.round(&1 / 1.0e6, 1)
loss = fn p, x -> Models.loss(x, p, layers, layer) end
recomputed = fn options -> fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), options) end end
to_binary = fn result -> Nx.Defn.Composite.traverse(result, &Nx.backend_transfer(&1, Nx.BinaryBackend)) end
flat = fn grads -> Nx.Defn.Composite.reduce(grads, [], &[Nx.flatten(&1) | &2]) |> Nx.concatenate() end

memory = fn gradient ->
  EXLA.Executable.memory_stats(EXLA.to_executable(gradient, [params, x], client: client)).temp_size_in_bytes
end

time = fn gradient ->
  jit = EXLA.jit(gradient, client: client)
  result = to_binary.(jit.(params, x))
  times = for _ <- 1..runs, do: elem(:timer.tc(fn -> to_binary.(jit.(params, x)) end), 0)
  {result, times |> Enum.sort() |> Enum.at(div(runs, 2)) |> Kernel./(1000) |> Float.round(1)}
end

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client} max_measured=#{max_measured}")
plain = fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end
plain_memory = memory.(plain)
{{_value, plain_grads}, plain_ms} = time.(plain)
IO.puts("plain: #{mb.(plain_memory)} MB, #{plain_ms} ms")

# DEFAULT=1 measures value_and_grad/3 without options and stops.
if System.get_env("DEFAULT") == "1" do
  {_result, ms} = time.(recomputed.([]))
  IO.puts("default: #{mb.(memory.(recomputed.([])))} MB, #{ms} ms")
  System.halt(0)
end

price = if p = System.get_env("PRICE"), do: [recompute_price: String.to_float(p)], else: []
# WHOLE=1 adds `whole_recomputations: true` to the start.
price = if System.get_env("WHOLE") == "1", do: price ++ [whole_recomputations: true], else: price
# The plans ask EXLA what it merges, as they do when EXLA compiles them.
price = price ++ [compiler: EXLA]

# ALL=N measures the N candidates with the lowest estimates, whatever the search would pick.
if n = System.get_env("ALL") do
  {value, gradients} = Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)

  for {options, estimate} <- value |> Nx.Defn.Recompute.candidates(gradients, price) |> Enum.take(String.to_integer(n)) do
    short = options |> Keyword.drop([:memory_budget, :recompute_price, :compiler]) |> Enum.map_join(" ", fn {k, v} -> "#{k}=#{v}" end)
    IO.puts("  all: estimate #{mb.(estimate)} MB, real #{mb.(memory.(recomputed.(options)))} MB  #{short}")
  end

  System.halt(0)
end

{search_us, found} =
  :timer.tc(fn ->
    {value, gradients} = Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)
    # TIMED=1 gives the search a function that runs a candidate.
    timed = if System.get_env("TIMED") == "1", do: [time: fn options -> options |> recomputed.() |> time.() |> elem(1) end], else: []
    budget = if mb = System.get_env("BUDGET_MB"), do: [memory_budget: String.to_integer(mb) * 1_000_000], else: []
    # STARTS=one searches from the default cut alone.
    starts = if System.get_env("STARTS") == "one", do: [starts: [[]]], else: []
    Nx.Defn.Recompute.search(value, gradients, [measure: &memory.(recomputed.(&1)), max_measured: max_measured] ++ price ++ timed ++ budget ++ starts)
  end)

for {{options, estimate, real, ms}, index} <- Enum.with_index(found.measured, 1) do
  short = options |> Keyword.drop([:mode, :memory_budget]) |> Enum.map_join(" ", fn {k, v} -> "#{k}=#{v}" end)
  IO.puts("  #{index}: estimate #{mb.(estimate)} MB, real #{mb.(real)} MB, #{ms || "-"} ms  #{short}")
end

{{_value, grads}, ms} = time.(recomputed.(found.options))
scale = flat.(plain_grads) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
diff = Nx.subtract(flat.(grads), flat.(plain_grads)) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

IO.puts(
  "found: #{mb.(found.memory)} MB (#{Float.round(100 * found.memory / plain_memory, 1)}% of plain), #{ms} ms (plain #{plain_ms}), " <>
    "search #{div(search_us, 1000)} ms for #{length(found.measured)} candidates, grad diff relative to max #{diff / scale}"
)

IO.puts("options: #{inspect(Keyword.drop(found.options, [:mode]))}")
