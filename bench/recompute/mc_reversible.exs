# Reversible layers: the activations are in two halves, and a layer is
#
#     y1 = x1 + F(x2)
#     y2 = x2 + G(y1)
#
# with F and G a dense layer with GELU each, so that its input is
#
#     x2 = y2 - G(y1)
#     x1 = y1 - F(x2)
#
# The gradient written by hand here starts from the output of the last
# layer and computes the input of each layer from its output on the way
# back, so that it reads nothing the forward pass computed but that
# output. It is compared with the plain gradient of the same model and with
# the plan the search finds for it.
#
# Usage: mix run mc_reversible.exs LAYERS WIDTH BATCH   (WIDTH is of both halves together)
# Env: BENCH_CLIENT (host|cuda), PRECISION (highest), SCALE (of the weights, default 0.03)
defmodule Reversible do
  def gelu(h), do: Nx.multiply(h, Nx.multiply(0.5, Nx.add(1.0, Nx.erf(Nx.divide(h, 1.4142135)))))

  def gelu_slope(h) do
    bell = Nx.multiply(Nx.exp(Nx.divide(Nx.multiply(h, h), -2)), 0.3989423)
    Nx.add(Nx.multiply(0.5, Nx.add(1.0, Nx.erf(Nx.divide(h, 1.4142135)))), Nx.multiply(h, bell))
  end

  def forward({f, g}, {x1, x2}, layers) do
    Enum.reduce(0..(layers - 1), {x1, x2}, fn i, {x1, x2} ->
      y1 = Nx.add(x1, gelu(Nx.dot(x2, f[i])))
      {y1, Nx.add(x2, gelu(Nx.dot(y1, g[i])))}
    end)
  end

  def loss(weights, x, layers) do
    {y1, y2} = forward(weights, x, layers)
    Nx.add(Nx.sum(y1), Nx.sum(y2))
  end

  def plain(weights, x, layers), do: Nx.Defn.value_and_grad(weights, &loss(&1, x, layers))

  # A dense layer with GELU run again at `x`: its result, and its gradients
  # for the weights and for `x` from the gradient of its result.
  defp again(x, weights, gradient) do
    h = Nx.dot(x, weights)
    gradient = Nx.multiply(gradient, gelu_slope(h))
    {gelu(h), Nx.dot(Nx.transpose(x), gradient), Nx.dot(gradient, Nx.transpose(weights))}
  end

  # With `tie: true` the output and the gradient of each layer go through
  # one barrier, so that a layer is inverted when its gradient arrives.
  def reversible({f, g} = weights, x, layers, opts \\ []) do
    {out1, out2} = forward(weights, x, layers)
    ones = &Nx.broadcast(Nx.tensor(1.0, type: Nx.type(&1)), &1)

    {{x1, x2}, _gradients, for_f, for_g} =
      Enum.reduce((layers - 1)..0//-1, {{out1, out2}, {ones.(out1), ones.(out2)}, [], []}, fn
        i, {{y1, y2}, {g1, g2}, for_f, for_g} ->
          {y1, y2, g1, g2} =
            if opts[:tie],
              do: Nx.Defn.Expr.metadata({y1, y2, g1, g2}, %{barrier: true, inspect: :barrier}),
              else: {y1, y2, g1, g2}

          {g_out, for_g_i, through_g} = again(y1, g[i], g2)
          x2 = Nx.subtract(y2, g_out)
          g1 = Nx.add(g1, through_g)
          {f_out, for_f_i, through_f} = again(x2, f[i], g1)
          x1 = Nx.subtract(y1, f_out)
          {{x1, x2}, {g1, Nx.add(g2, through_f)}, [for_f_i | for_f], [for_g_i | for_g]}
      end)

    {given1, given2} = x
    # How far the input computed back from the output is from the input.
    drift = Nx.max(Nx.reduce_max(Nx.abs(Nx.subtract(x1, given1))), Nx.reduce_max(Nx.abs(Nx.subtract(x2, given2))))
    {Nx.add(Nx.sum(out1), Nx.sum(out2)), {Nx.stack(for_f), Nx.stack(for_g)}, drift}
  end
end

[layers, width, batch] = Enum.map(System.argv(), &String.to_integer/1)
half = div(width, 2)
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
Nx.default_backend({EXLA.Backend, client: client})
rand = fn shape, seed, scale -> Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0) end
scale = String.to_float(System.get_env("SCALE", "0.03"))
weights = {rand.({layers, half, half}, 1, scale), rand.({layers, half, half}, 2, scale)}
x = {rand.({batch, half}, 3, 1.0), rand.({batch, half}, 4, 1.0)}
mb = &Float.round(&1 / 1.0e6, 1)

# PRECISION=highest keeps the GPU from rounding the operands of a product.
precision =
  case System.get_env("PRECISION") do
    nil -> []
    precision -> [precision: String.to_atom(precision)]
  end

IO.puts("== #{layers} layers, width #{width}, batch #{batch}, #{client} #{inspect(precision)}; the activations of one layer are #{mb.(batch * width * 4)} MB")
{_, {reference_f, reference_g}} = EXLA.jit(&Reversible.plain(&1, &2, layers), [client: client] ++ precision).(weights, x)

variants = [
  {"plain", &Reversible.plain(&1, &2, layers), []},
  {"search", &Reversible.plain(&1, &2, layers), [recompute: true]},
  {"reversible", &Reversible.reversible(&1, &2, layers), []},
  {"reversible, tied", &Reversible.reversible(&1, &2, layers, tie: true), []}
]

for {name, step, options} <- variants do
  options = [client: client] ++ precision ++ options
  bytes = EXLA.Executable.memory_stats(EXLA.to_executable(step, [weights, x], options)).temp_size_in_bytes
  jit = EXLA.jit(step, options)
  result = jit.(weights, x)
  {for_f, for_g} = elem(result, 1)

  diff =
    for {new, old} <- [{for_f, reference_f}, {for_g, reference_g}] do
      error = Nx.subtract(new, old) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
      error / (old |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number())
    end
    |> Enum.max()

  times = for _ <- 1..7, do: elem(:timer.tc(fn -> jit.(weights, x) |> elem(0) |> Nx.to_number() end), 0)
  ms = times |> Enum.sort() |> Enum.at(3) |> Kernel./(1000) |> Float.round(1)
  drift = if tuple_size(result) == 3, do: ", input computed back is off by at most #{Nx.to_number(elem(result, 2))}", else: ""
  IO.puts("#{name}: #{mb.(bytes)} MB, #{ms} ms, gradient differs from plain by #{Float.round(diff, 8)} of its largest entry#{drift}")
end
