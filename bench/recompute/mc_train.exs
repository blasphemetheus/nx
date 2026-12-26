# Trains a model for STEPS steps of gradient descent plain and with the
# plan the search finds, from the same weights, and compares the losses.
# Usage: mix run mc_train.exs gelu_split|encoder_split LAYERS WIDTH BATCH
# Env: BENCH_CLIENT (host|cuda), STEPS (default 300), RATE (default 0.01)
Code.require_file("mc_models.exs", __DIR__)
[model, layers, width, batch] = System.argv()
[layers, width, batch] = Enum.map([layers, width, batch], &String.to_integer/1)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
steps = String.to_integer(System.get_env("STEPS", "300"))
rate = String.to_float(System.get_env("RATE", "0.01"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed, scale -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0) end

{layer, params, x} =
  case model do
    "gelu_split" ->
      scale = 1.4 / :math.sqrt(width)
      {&Models.dense_gelu_split/3, Map.new(0..(layers - 1), &{&1, rand.({width, width}, &1, scale)}), rand.({batch, width}, 99, 1.0)}

    "encoder_split" ->
      shapes = [q: {width, width}, k: {width, width}, v: {width, width}, o: {width, width}, up: {width, 4 * width}, down: {4 * width, width}]
      p = for i <- 0..(layers - 1), {{name, shape}, n} <- Enum.with_index(shapes), into: %{}, do: {{name, i}, rand.(shape, 10 * i + n, 0.03)}
      {&Models.encoder_split/3, p, rand.({batch, 128, width}, 99, 1.0)}
  end

target = rand.(Nx.shape(x), 7, 1.0)

step = fn params, x, target ->
  {loss, grads} =
    Nx.Defn.value_and_grad(params, fn params ->
      out = Enum.reduce(0..(layers - 1), x, &layer.(&2, params, &1))
      Nx.mean(Nx.pow(Nx.subtract(out, target), 2))
    end)

  {loss, Map.new(params, fn {k, v} -> {k, Nx.subtract(v, Nx.multiply(grads[k], rate))} end)}
end

found = EXLA.Defn.Recompute.search(step, [params, x, target], client: client)

train = fn options ->
  jit = EXLA.jit(step, [client: client] ++ options)

  {losses, params} =
    Enum.map_reduce(1..steps, params, fn _, params ->
      {loss, params} = jit.(params, x, target)
      {Nx.to_number(loss), params}
    end)

  {losses, params}
end

{plain, plain_params} = train.([])
{again, _} = train.([])
{planned, planned_params} = train.(recompute: found.options)

relative = fn a, b -> Enum.zip_with(a, b, fn a, b -> abs(a - b) / abs(a) end) |> Enum.max() end

weights =
  for {key, w} <- plain_params do
    scale = w |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    (Nx.subtract(w, planned_params[key]) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()) / scale
  end
  |> Enum.max()

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client} steps=#{steps} rate=#{rate}")
IO.puts("loss plain: #{hd(plain)} -> #{Enum.at(plain, div(steps, 2))} -> #{List.last(plain)}")
IO.puts("loss planned: #{hd(planned)} -> #{Enum.at(planned, div(steps, 2))} -> #{List.last(planned)}")
IO.puts("largest relative difference of the loss over the run: planned #{relative.(plain, planned)}, plain run twice #{relative.(plain, again)}")
IO.puts("largest difference of a weight at the end, relative to the largest weight of its tensor: #{weights}")
