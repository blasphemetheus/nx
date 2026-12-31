# The gradient of a dense model as two programs: a forward one that returns
# the loss and the result of each `dot`, and a backward one that takes
# those and returns the gradient. It keeps what the default cut keeps, and
# the order between the two is fixed by running one after the other.
# Usage: mix run mc_split.exs MODEL LAYERS WIDTH BATCH   (MODEL: relu | gelu)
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

w = rand.({layers, width, width}, 1, 0.03)
x = rand.({batch, width}, 2, 1.0)
params = %{w: w}

{layer, activation} =
  case model do
    "relu" -> {&Models.dense_relu/3, &Nx.max(&1, 0)}
    "gelu" -> {&Models.dense_gelu/3, &Models.gelu/1}
  end

mb = &Float.round(&1 / 1.0e6, 1)
loss = fn p, x -> Models.loss(x, p, layers, layer) end
plain = fn p, x -> Nx.Defn.value_and_grad(p, &loss.(&1, x)) end
cut = fn p, x -> Nx.Defn.Recompute.value_and_grad(p, &loss.(&1, x)) end
to_binary = fn result -> Nx.Defn.Composite.traverse(result, &Nx.backend_transfer(&1, Nx.BinaryBackend)) end

# The loss and the result of the `dot` of each layer.
forward = fn w, x ->
  {last, dots} =
    Enum.reduce(0..(layers - 1), {x, []}, fn i, {hidden, dots} ->
      dot = Nx.dot(hidden, w[i])
      {activation.(dot), [dot | dots]}
    end)

  {Nx.sum(last), dots |> Enum.reverse() |> List.to_tuple()}
end

# The gradient from the results of the `dot`s. The activations are computed
# again from them.
backward = fn w, x, dots ->
  last = elem(dots, layers - 1)
  seed = Nx.Defn.grad(last, &Nx.sum(activation.(&1)))

  {grads, _seed} =
    Enum.reduce((layers - 1)..0//-1, {[], seed}, fn i, {grads, seed} ->
      seed = Nx.Defn.Kernel.stop_grad(seed)

      if i == 0 do
        {[Nx.Defn.grad(w[i], &Nx.sum(Nx.multiply(Nx.dot(x, &1), seed))) | grads], seed}
      else
        {grad, seed} =
          Nx.Defn.grad({w[i], elem(dots, i - 1)}, fn {weights, dot} ->
            Nx.sum(Nx.multiply(Nx.dot(activation.(dot), weights), seed))
          end)

        {[grad | grads], seed}
      end
    end)

  Nx.stack(grads)
end

stats = fn fun, args -> EXLA.Executable.memory_stats(EXLA.to_executable(fun, args, client: client)) end

median = fn fun ->
  fun.()
  times = for _ <- 1..runs, do: elem(:timer.tc(fun), 0)
  times |> Enum.sort() |> Enum.at(div(runs, 2)) |> Kernel./(1000) |> Float.round(1)
end

IO.puts("== #{model} layers=#{layers} width=#{width} batch=#{batch} client=#{client}")

for {name, fun} <- [{"plain", plain}, {"default cut", cut}] do
  jit = EXLA.jit(fun, client: client)
  ms = median.(fn -> to_binary.(jit.(params, x)) end)
  IO.puts("#{name}, one program: #{mb.(stats.(fun, [params, x]).temp_size_in_bytes)} MB, #{ms} ms")
end

forward_jit = EXLA.jit(forward, client: client)
backward_jit = EXLA.jit(backward, client: client)
{_loss, dots} = forward_jit.(w, x)

forward_stats = stats.(forward, [w, x])
backward_stats = stats.(backward, [w, x, dots])
kept = dots |> Tuple.to_list() |> Enum.map(&Nx.byte_size/1) |> Enum.sum()

# The results kept are outputs of the first program and arguments of the
# second, so neither counts them among its temporaries.
forward_peak = forward_stats.temp_size_in_bytes + kept
backward_peak = backward_stats.temp_size_in_bytes + kept

ms =
  median.(fn ->
    {loss, dots} = forward_jit.(w, x)
    to_binary.({loss, backward_jit.(w, x, dots)})
  end)

{{_loss, plain_grads}, _} = {to_binary.(EXLA.jit(plain, client: client).(params, x)), nil}
grads = to_binary.(backward_jit.(w, x, dots))
scale = plain_grads.w |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
diff = Nx.subtract(grads, plain_grads.w) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

IO.puts(
  "two programs: #{mb.(max(forward_peak, backward_peak))} MB, #{ms} ms " <>
    "(kept #{mb.(kept)} MB; forward #{mb.(forward_stats.temp_size_in_bytes)} MB of temporaries, " <>
    "backward #{mb.(backward_stats.temp_size_in_bytes)} MB), grad diff relative to max #{diff / scale}"
)
