# The three benchmark models, shared by the scratch scripts.
defmodule Models do
  def dense_relu(x, p, i), do: x |> Nx.dot(p.w[i]) |> Nx.max(0)

  def gelu(h), do: Nx.multiply(h, Nx.multiply(0.5, Nx.add(1.0, Nx.erf(Nx.divide(h, 1.4142135)))))
  def dense_gelu(x, p, i), do: x |> Nx.dot(p.w[i]) |> gelu()

  def norm(x) do
    x = Nx.subtract(x, Nx.mean(x, axes: [-1], keep_axes: true))
    Nx.divide(x, Nx.sqrt(Nx.add(Nx.mean(Nx.multiply(x, x), axes: [-1], keep_axes: true), 1.0e-5)))
  end

  def softmax(x) do
    e = Nx.exp(Nx.subtract(x, Nx.Defn.Kernel.stop_grad(Nx.reduce_max(x, axes: [-1], keep_axes: true))))
    Nx.divide(e, Nx.sum(e, axes: [-1], keep_axes: true))
  end

  def encoder(x, p, i) do
    {b, t, d} = Nx.shape(x)
    h = 8
    split = fn y -> Nx.reshape(y, {b, t, h, div(d, h)}) |> Nx.transpose(axes: [0, 2, 1, 3]) end
    n = norm(x)
    [q, k, v] = for w <- [p.q, p.k, p.v], do: split.(Nx.dot(n, w[i]))
    a = Nx.dot(q, [3], [0, 1], k, [3], [0, 1]) |> Nx.divide(:math.sqrt(div(d, h))) |> softmax()
    o = Nx.dot(a, [3], [0, 1], v, [2], [0, 1]) |> Nx.transpose(axes: [0, 2, 1, 3]) |> Nx.reshape({b, t, d})
    x = Nx.add(x, Nx.dot(o, p.o[i]))
    Nx.add(x, norm(x) |> Nx.dot(p.up[i]) |> gelu() |> Nx.dot(p.down[i]))
  end

  def loss(x, p, layers, layer), do: Nx.sum(Enum.reduce(0..(layers - 1), x, &layer.(&2, p, &1)))
end
