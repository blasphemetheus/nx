# The measured search started from each of the options that shape the cut.
# Usage: mix run mc_judge.exs MODEL LAYERS WIDTH BATCH
# Env: BENCH_CLIENT (host|cuda)
Code.require_file("mc_models.exs", __DIR__)

[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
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

bases = [
  {"conservative", []},
  {"aggressive", [mode: :aggressive]},
  {"price 0.003", [recompute_price: 0.003]},
  {"price 0.003 + whole", [recompute_price: 0.003, whole_recomputations: true]},
  {"price 0", [recompute_price: 0]},
  {"whole", [whole_recomputations: true]},
  {"merged never kept", [merged_keep_cost: :infinity]},
  {"ban backward", [ban_materialized_backward: true]},
  {"ban reductions", [ban_reductions: true]},
  {"views", [recompute_views: true]},
  {"distance 1.1", [distance_weight: 1.1]}
]

# BASES=2: the options that did something, on top of a price.
bases =
  if System.get_env("BASES") == "2" do
    price = [recompute_price: 0.003]
    whole = price ++ [whole_recomputations: true]

    [
      {"conservative", []},
      {"whole", [whole_recomputations: true]},
      {"price 0.003", price},
      {"price + whole", whole}
    ]
  else
    bases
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

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client}")
plain = fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end
plain_memory = memory.(plain)
{{_value, plain_grads}, plain_ms} = time.(plain)
scale = flat.(plain_grads) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
IO.puts("plain: #{mb.(plain_memory)} MB, #{plain_ms} ms")
budget = round(0.6 * plain_memory)

{value, gradients} = Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)

for {name, base} <- bases do
  # The cut alone, with the default copies and no ties.
  cut_memory = memory.(recomputed.(base))
  {_result, cut_ms} = time.(recomputed.(base))

  line =
    for {label, extra} <- [{"least", []}, {"budget #{mb.(budget)}", [memory_budget: budget]}] do
      {search_us, found} =
        :timer.tc(fn -> Nx.Defn.Recompute.search(value, gradients, [measure: &memory.(recomputed.(&1))] ++ base ++ extra) end)

      {{_value, grads}, ms} = time.(recomputed.(found.options))
      diff = Nx.subtract(flat.(grads), flat.(plain_grads)) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
      ok = if diff / scale < 1.0e-4, do: "", else: " GRAD DIFF #{diff / scale}"
      "#{label}: #{mb.(found.memory)} MB #{ms} ms (search #{div(search_us, 1000)} ms)#{ok}"
    end

  IO.puts("#{String.pad_trailing(name, 20)} cut: #{mb.(cut_memory)} MB #{cut_ms} ms | #{Enum.join(line, " | ")}")
end
