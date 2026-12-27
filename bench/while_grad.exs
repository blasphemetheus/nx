# The gradient of dense + GELU layers run by a `while`, with the backward
# loop written by hand under different schedules of what it keeps:
#
#   rule_N     Nx.Defn.value_and_grad/2 over the loop, keeping the states of
#              N evenly spaced iterations, for each N in SLOTS
#   unrolled   the same layers without a loop
#   keep_all   the forward loop writes every state to a buffer
#   segments   it writes one state in K, and the backward loop computes the
#              K states of a segment again into a second buffer
#   fixed      it writes one state in K, and the backward loop computes each
#              state again from the one written before it
#   fixed_one  `fixed` with one state kept, which is what the rule keeps
#   flat_one   `fixed_one` as a single loop whose turns take either a layer
#              or a gradient step, which is how the rule is written
#
# Usage, from exla/: mix run ../bench/while_grad.exs STEPS K BATCH
# (K divides STEPS)
# Env: BENCH_CLIENT (host|cuda), WIDTH (default 1024), SLOTS (default 8),
# SKIP (names to skip); SLOTS and SKIP are separated by commas
defmodule Loop do
  import Nx.Defn

  defn gelu(h), do: h * (0.5 * (1.0 + Nx.erf(h / 1.4142135)))

  defn gelu_slope(h),
    do: 0.5 * (1.0 + Nx.erf(h / 1.4142135)) + h * Nx.exp(-h * h / 2) * 0.3989423

  defn layer(x, weights), do: gelu(Nx.dot(x, weights))

  # The gradients of the weights and of the input of a layer, from the
  # gradient of its output.
  defn back(x, weights, g) do
    g = g * gelu_slope(Nx.dot(x, weights))
    {Nx.dot(Nx.transpose(x), g), Nx.dot(g, Nx.transpose(weights))}
  end

  deftransformp stacked(count, like), do: Tuple.insert_at(Nx.shape(like), 0, count)
  deftransformp unroll(x, w, n), do: Enum.reduce(0..(n - 1), x, &layer(&2, w[&1]))

  defn in_while(w, x, opts \\ []) do
    {x, _, _} =
      while {x, w, i = 0}, i < opts[:n] do
        {layer(x, w[i]), w, i + 1}
      end

    Nx.sum(x)
  end

  defn rule(w, x, opts \\ []), do: value_and_grad(w, &in_while(&1, x, opts))
  defn unrolled(w, x, opts \\ []), do: value_and_grad(w, &Nx.sum(unroll(x, &1, opts[:n])))

  defn keep_all(w, x, opts \\ []) do
    n = opts[:n]

    {out, states, _, _} =
      while {x, states = Nx.broadcast(0.0, stacked(n, x)), w, i = 0}, i < n do
        {layer(x, w[i]), Nx.put_slice(states, [i, 0, 0], Nx.new_axis(x, 0)), w, i + 1}
      end

    {_, grads, _, _, _} =
      while {g = Nx.broadcast(1.0, out), grads = Nx.broadcast(0.0, w), states, w, i = n - 1},
            i >= 0 do
        {for_weights, g} = back(states[i], w[i], g)
        {g, Nx.put_slice(grads, [i, 0, 0], Nx.new_axis(for_weights, 0)), states, w, i - 1}
      end

    {Nx.sum(out), grads}
  end

  # The forward loop of `segments` and `fixed`: the state at the start of
  # each run of K layers.
  defn checkpointed(w, x, opts \\ []) do
    k = opts[:k]
    count = opts[:count]

    {out, kept, _, _} =
      while {x, kept = Nx.broadcast(0.0, stacked(count, x)), w, s = 0}, s < count do
        kept = Nx.put_slice(kept, [s, 0, 0], Nx.new_axis(x, 0))

        {x, _, _, _} =
          while {x, w, s, j = 0}, j < k do
            {layer(x, w[s * k + j]), w, s, j + 1}
          end

        {x, kept, w, s + 1}
      end

    {out, kept}
  end

  defn segments(w, x, opts \\ []) do
    k = opts[:k]
    {out, kept} = checkpointed(w, x, opts)

    {_, grads, _, _, _} =
      while {g = Nx.broadcast(1.0, out), grads = Nx.broadcast(0.0, w), kept, w,
             s = opts[:count] - 1},
            s >= 0 do
        first = kept[s]

        states =
          Nx.put_slice(Nx.broadcast(0.0, stacked(k, first)), [0, 0, 0], Nx.new_axis(first, 0))

        {_, states, _, _, _} =
          while {x = first, states, w, s, j = 1}, j < k do
            x = layer(x, w[s * k + j - 1])
            {x, Nx.put_slice(states, [j, 0, 0], Nx.new_axis(x, 0)), w, s, j + 1}
          end

        {g, grads, _, _, _, _} =
          while {g, grads, states, w, s, j = k - 1}, j >= 0 do
            {for_weights, g} = back(states[j], w[s * k + j], g)
            grads = Nx.put_slice(grads, [s * k + j, 0, 0], Nx.new_axis(for_weights, 0))
            {g, grads, states, w, s, j - 1}
          end

        {g, grads, kept, w, s - 1}
      end

    {Nx.sum(out), grads}
  end

  defn fixed(w, x, opts \\ []) do
    k = opts[:k]
    {out, kept} = checkpointed(w, x, opts)

    {_, grads, _, _, _} =
      while {g = Nx.broadcast(1.0, out), grads = Nx.broadcast(0.0, w), kept, w, i = opts[:n] - 1},
            i >= 0 do
        s = Nx.quotient(i, k)

        {x, _, _, _} =
          while {x = kept[s], w, j = s * k, i}, j < i do
            {layer(x, w[j]), w, j + 1, i}
          end

        {for_weights, g} = back(x, w[i], g)
        {g, Nx.put_slice(grads, [i, 0, 0], Nx.new_axis(for_weights, 0)), kept, w, i - 1}
      end

    {Nx.sum(out), grads}
  end

  # One state kept and one loop: a turn takes either a layer or a gradient
  # step, which is how the rule is written.
  defn flat_one(w, x, opts \\ []) do
    n = opts[:n]

    {out, _, _} =
      while {out = x, w, i = 0}, i < n do
        {layer(out, w[i]), w, i + 1}
      end

    {_, _, grads, _, _, _, _} =
      while {state = x, g = Nx.broadcast(1.0, out), grads = Nx.broadcast(0.0, w), w, k = n, j = 0,
             x},
            k > 0 do
        if j < k - 1 do
          {layer(state, w[j]), g, grads, w, k, j + 1, x}
        else
          {for_weights, g} = back(state, w[k - 1], g)
          grads = Nx.put_slice(grads, [k - 1, 0, 0], Nx.new_axis(for_weights, 0))
          {x, g, grads, w, k - 1, 0, x}
        end
      end

    {Nx.sum(out), grads}
  end
end

[n, k, batch] = Enum.map(System.argv(), &String.to_integer/1)
width = String.to_integer(System.get_env("WIDTH", "1024"))
client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
Nx.default_backend({EXLA.Backend, client: client})

rand = fn shape, seed, scale ->
  Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0)
end

w = rand.({n, width, width}, 1, 0.03)
x = rand.({batch, width}, 2, 1.0)
opts = [n: n, k: k, count: div(n, k)]
mb = &Float.round(&1 / 1.0e6, 1)

IO.puts(
  "== #{n} steps, k #{k}, batch #{batch}, width #{width}, #{client}; one state is #{mb.(batch * width * 4)} MB"
)

{_, reference} = EXLA.jit(&Loop.unrolled(&1, &2, opts), client: client).(w, x)
scale = reference |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

slots = System.get_env("SLOTS", "8") |> String.split(",") |> Enum.map(&String.to_integer/1)

# The option is not read by the function. It makes each a different function
# to compile.
rules = for count <- slots, do: {:"rule_#{count}", &Loop.rule(&1, &2, [slots: count] ++ opts)}

variants = [
  unrolled: &Loop.unrolled(&1, &2, opts),
  keep_all: &Loop.keep_all(&1, &2, opts),
  segments: &Loop.segments(&1, &2, opts),
  fixed: &Loop.fixed(&1, &2, opts),
  # One state kept, as the rule has it, with the loops written by hand.
  fixed_one: &Loop.fixed(&1, &2, n: n, k: n, count: 1),
  flat_one: &Loop.flat_one(&1, &2, opts)
]

skip = System.get_env("SKIP", "") |> String.split(",", trim: true) |> Enum.map(&String.to_atom/1)

for {name, step} <- rules ++ variants, name not in skip do
  with "rule_" <> count <- Atom.to_string(name) do
    Application.put_env(:nx, :while_grad_checkpoints, String.to_integer(count))
  end

  bytes =
    EXLA.Executable.memory_stats(EXLA.to_executable(step, [w, x], client: client)).temp_size_in_bytes

  jit = EXLA.jit(step, client: client)
  {_, grad} = jit.(w, x)
  diff = (Nx.subtract(grad, reference) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()) / scale
  times = for _ <- 1..5, do: elem(:timer.tc(fn -> jit.(w, x) |> elem(0) |> Nx.to_number() end), 0)
  ms = times |> Enum.sort() |> Enum.at(2) |> Kernel./(1000) |> Float.round(1)

  IO.puts(
    "#{name}: #{mb.(bytes)} MB, #{ms} ms, gradient differs from unrolled by #{Float.round(diff, 8)} of its largest entry"
  )
end
