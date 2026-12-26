# A batch whose plain training step does not fit in the memory of the
# device, run plain and with the plan.
# Usage: mix run mc_oom.exs MODEL LAYERS WIDTH BATCH   (models of mc_step.exs with split weights)
# Env: BENCH_CLIENT (host|cuda)
Code.require_file("mc_models.exs", __DIR__)
[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "cuda"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed, scale -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0) end

{layer, params, x} =
  case model do
    "gelu_split" ->
      {&Models.dense_gelu_split/3, Map.new(0..(layers - 1), &{&1, rand.({width, width}, &1, 0.03)}), rand.({batch, width}, 99, 1.0)}

    "encoder_split" ->
      shapes = [q: {width, width}, k: {width, width}, v: {width, width}, o: {width, width}, up: {width, 4 * width}, down: {4 * width, width}]
      p = for i <- 0..(layers - 1), {{name, shape}, n} <- Enum.with_index(shapes), into: %{}, do: {{name, i}, rand.(shape, 10 * i + n, 0.03)}
      {&Models.encoder_split/3, p, rand.({batch, 128, width}, 99, 1.0)}
  end

step = fn params, x ->
  {loss, grads} = Nx.Defn.value_and_grad(params, &Models.loss(x, &1, layers, layer))
  {loss, Map.new(params, fn {k, v} -> {k, Nx.subtract(v, Nx.multiply(grads[k], 1.0e-6))} end)}
end

gb = &Float.round(&1 / 1.0e9, 2)
bytes = &EXLA.Executable.memory_stats(EXLA.to_executable(step, [params, x], [client: client] ++ &1)).temp_size_in_bytes
IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client}, input #{gb.(Nx.byte_size(x))} GB")

run = fn name, options ->
  planned = gb.(bytes.(options))

  try do
    jit = EXLA.jit(step, [client: client] ++ options)
    {loss, new} = jit.(params, x)
    {us, {loss2, _}} = :timer.tc(fn -> {l, p} = jit.(new, x); {Nx.to_number(l), p} end)
    IO.puts("#{name}: compiled to #{planned} GB, ran: loss #{Nx.to_number(loss)} then #{loss2}, #{div(us, 1000)} ms a step")
  rescue
    error in EXLA.OutOfMemoryError ->
      IO.puts("#{name}: compiled to #{planned} GB, out of memory: #{error |> Exception.message() |> String.split("\n") |> Enum.at(1)}")
  end
end

run.("plain", [])
run.("recompute: true", recompute: true)
{us, found} = :timer.tc(fn -> EXLA.Defn.Recompute.search(step, [params, x], client: client) end)
IO.puts("search took #{div(us, 1000)} ms")
run.("search", recompute: found.options)
