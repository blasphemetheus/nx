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
IO.puts("recompute: true: #{mb.(bytes.(recompute: true))} MB, #{ms.(recompute: true)} ms")
{us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client) end)
IO.puts("search: #{mb.(found.memory)} MB, #{ms.(recompute: found.options)} ms, found in #{div(us, 1000)} ms")
{us, _} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client) end)
IO.puts("search again: #{div(us, 1000)} ms")
