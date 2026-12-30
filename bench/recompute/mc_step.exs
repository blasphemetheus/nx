# The `:recompute` compiler option on a training step that calls
# Nx.Defn.value_and_grad/2 itself, and EXLA.Defn.Recompute.search/3.
# Usage: mix run mc_step.exs gelu|encoder LAYERS WIDTH BATCH
# Env: BENCH_CLIENT (host|cuda)
Code.require_file("mc_models.exs", __DIR__)
[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed, scale -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0) end
{layer, params, x} =
  case model do
    "gelu" -> {&Models.dense_gelu/3, %{w: rand.({layers, width, width}, 1, 0.03)}, rand.({batch, width}, 2, 1.0)}
    "encoder" ->
      w = fn seed, a, b -> rand.({layers, a, b}, seed, 0.03) end
      p = %{q: w.(1, width, width), k: w.(2, width, width), v: w.(3, width, width), o: w.(4, width, width),
            up: w.(5, width, 4 * width), down: w.(6, 4 * width, width)}
      {&Models.encoder/3, p, rand.({batch, 128, width}, 7, 1.0)}

    # One tensor of weights for each layer.
    "gelu_split" ->
      {&Models.dense_gelu_split/3, Map.new(0..(layers - 1), &{&1, rand.({width, width}, &1, 0.03)}), rand.({batch, width}, 99, 1.0)}

    "relu_split" ->
      {&Models.dense_relu_split/3, Map.new(0..(layers - 1), &{&1, rand.({width, width}, &1, 0.03)}), rand.({batch, width}, 99, 1.0)}

    "encoder_split" ->
      shapes = [q: {width, width}, k: {width, width}, v: {width, width}, o: {width, width}, up: {width, 4 * width}, down: {4 * width, width}]
      p = for i <- 0..(layers - 1), {{name, shape}, n} <- Enum.with_index(shapes), into: %{}, do: {{name, i}, rand.(shape, 10 * i + n, 0.03)}
      {&Models.encoder_split/3, p, rand.({batch, 128, width}, 99, 1.0)}

    # WIDTH is the number of channels, on images of 32 by 32.
    "conv" ->
      {&Models.conv_gelu/3, Map.new(0..(layers - 1), &{&1, rand.({width, width, 3, 3}, &1, 0.03)}), rand.({batch, width, 32, 32}, 99, 1.0)}
  end
# Plain SGD: nothing here knows about the planner.
step = fn params, x ->
  {loss, grads} = Nx.Defn.value_and_grad(params, &Models.loss(x, &1, layers, layer))
  {loss, Map.new(params, fn {k, v} -> {k, Nx.subtract(v, Nx.multiply(grads[k], 0.01))} end)}
end
mb = &Float.round(&1 / 1.0e6, 1)
bytes = &EXLA.Executable.memory_stats(EXLA.to_executable(step, [params, x], [client: client] ++ &1)).temp_size_in_bytes
ms = fn options ->
  jit = EXLA.jit(step, [client: client] ++ options)
  jit.(params, x)
  times = for _ <- 1..9, do: elem(:timer.tc(fn -> jit.(params, x) |> elem(0) |> Nx.to_number() end), 0)
  times |> Enum.sort() |> Enum.at(4) |> Kernel./(1000) |> Float.round(1)
end
IO.puts("== #{model} #{client}")
IO.puts("plain: #{mb.(bytes.([]))} MB, #{ms.([])} ms")
IO.puts("default plan: #{mb.(bytes.(recompute: []))} MB, #{ms.(recompute: [])} ms")
{us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client) end)
candidates = found.searches |> Enum.map(&length(&1.measured)) |> Enum.sum()
IO.puts("search: #{mb.(found.memory)} MB, #{ms.(recompute: found.options)} ms, found in #{div(us, 1000)} ms for #{candidates} candidates")

# With MORE set: the plans of the starts of the search as they are, and the
# search with the other rule for what a budget drops.
if System.get_env("MORE") do
  for {label, plan} <- [{"price 0.003", [recompute_price: 0.003]}, {"price 0.003, whole recomputations", [recompute_price: 0.003, whole_recomputations: true]}] do
    IO.puts("#{label}, not searched: #{mb.(bytes.(recompute: plan))} MB, #{ms.(recompute: plan)} ms")
  end

  # EXTRA holds options added to every start of the second search.
  extra = "EXTRA" |> System.get_env("[drops: :best]") |> Code.eval_string() |> elem(0)
  starts = for start <- [[], [recompute_price: 0.003], [recompute_price: 0.003, whole_recomputations: true]], do: start ++ extra
  {us, best} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client, starts: starts) end)
  candidates = best.searches |> Enum.map(&length(&1.measured)) |> Enum.sum()
  IO.puts("search, #{inspect(extra)}: #{mb.(best.memory)} MB, #{ms.(recompute: best.options)} ms, found in #{div(us, 1000)} ms for #{candidates} candidates")

  # What each search measured: the estimate, the memory and the options.
  for {label, result} <- [{"search", found}, {"second", best}], search <- result.searches, {options, estimate, memory, _time} <- search.measured do
    IO.puts("  #{label}: estimate #{mb.(estimate)} MB, measured #{mb.(memory)} MB  #{inspect(Keyword.drop(options, [:compiler]))}")
  end
end

# The weights after one step, against those of the plain step.
{_loss, plain} = EXLA.jit(step, client: client).(params, x)
{_loss, planned} = EXLA.jit(step, client: client, recompute: found.options).(params, x)

diff =
  for {key, weights} <- plain do
    change = Nx.subtract(weights, params[key]) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    error = Nx.subtract(weights, planned[key]) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    error / max(change, 1.0e-30)
  end
  |> Enum.max()

IO.puts("update differs from plain by at most #{Float.round(diff * 1.0, 8)} of the largest change")
{us, _} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client) end)
IO.puts("search again: #{div(us, 1000)} ms")
