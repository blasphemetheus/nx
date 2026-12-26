# The plan the search finds with each choice of what the planner marks as
# early, and with EXLA acting on the marks or not (`release_early:`).
# Usage: mix run mc_ties.exs MODEL LAYERS WIDTH BATCH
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

mb = &Float.round(&1 / 1.0e6, 1)
loss = fn p, x -> Models.loss(x, p, layers, layer) end
plain = fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end
recomputed = fn options -> fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x), options) end end
to_binary = fn result -> Nx.Defn.Composite.traverse(result, &Nx.backend_transfer(&1, Nx.BinaryBackend)) end
flat = fn grads -> Nx.Defn.Composite.reduce(grads, [], &[Nx.flatten(&1) | &2]) |> Nx.concatenate() end

memory = fn gradient, release ->
  EXLA.Executable.memory_stats(
    EXLA.to_executable(gradient, [params, x], client: client, release_early: release)
  ).temp_size_in_bytes
end

time = fn gradient, release ->
  jit = EXLA.jit(gradient, client: client, release_early: release)
  result = to_binary.(jit.(params, x))
  times = for _ <- 1..runs, do: elem(:timer.tc(fn -> to_binary.(jit.(params, x)) end), 0)
  {result, times |> Enum.sort() |> Enum.at(div(runs, 2)) |> Kernel./(1000) |> Float.round(1)}
end

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client}")
{{_value, plain_grads}, plain_ms} = time.(plain, false)
scale = flat.(plain_grads) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
IO.puts("plain: #{mb.(memory.(plain, false))} MB, #{plain_ms} ms")

{value, gradients} = Nx.Defn.debug_expr(fn p, x -> Nx.Defn.Recompute.trace(p, &loss.(&1, x)) end).(params, x)
found = Nx.Defn.Recompute.search(value, gradients, measure: &memory.(recomputed.(&1), [:marks]))
base = Keyword.drop(found.options, [:mark_value, :mark_gradients])
IO.puts("search: #{inspect(Keyword.drop(found.options, [:memory_budget]))}, #{mb.(found.memory)} MB")

none = [mark_value: false, mark_gradients: false]
both = [mark_value: true, mark_gradients: true]

rows = [
  {"no marks", none, [:marks]},
  {"value marked", [mark_value: true, mark_gradients: false], [:marks]},
  {"gradients marked", [mark_value: false, mark_gradients: true], [:marks]},
  {"both marked", both, [:marks]},
  {"both marked, exla not acting", both, false},
  {"planner asks the compiler", [], [:marks]},
  {"planner asks the compiler, exla not acting", [], false},
  {"no marks, exla products and outputs", none, [:products, :outputs]}
]

for {name, options, release} <- rows do
  gradient = recomputed.(base ++ options)
  {{_value, grads}, ms} = time.(gradient, release)
  diff = Nx.subtract(flat.(grads), flat.(plain_grads)) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
  IO.puts("#{name}: #{mb.(memory.(gradient, release))} MB, #{ms} ms, diff #{Float.round(diff / scale, 9)}")
end
