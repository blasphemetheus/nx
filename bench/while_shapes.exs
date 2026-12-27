# The gradient of `while` loops of different shapes, as Nx.Defn computes it:
#
#   rnn      a recurrent layer over a sequence, differentiated in its weights
#   euler    explicit Euler steps of a pendulum: a cheap element-wise body on
#            a large state
#   small    many iterations of a cheap body on a small state
#   newton   Newton's iteration for a square root, run until it converges:
#            the number of iterations depends on the data
#
# Usage, from exla/: mix run ../bench/while_shapes.exs
# Env: BENCH_CLIENT (host|cuda|evaluator), ONLY (names, separated by commas)
defmodule Shapes do
  import Nx.Defn

  defn rnn(weights, inputs, start) do
    value_and_grad(weights, fn weights ->
      {hidden, _, _, _} =
        while {hidden = start, weights, inputs, i = 0}, i < Nx.axis_size(inputs, 0) do
          {Nx.tanh(Nx.dot(hidden, weights) + inputs[i]), weights, inputs, i + 1}
        end

      Nx.sum(hidden)
    end)
  end

  defn euler(start, opts \\ []) do
    value_and_grad(start, fn start ->
      {angle, _, _} =
        while {angle = start, speed = start * 0, i = 0}, i < opts[:steps] do
          {angle + 0.01 * speed, speed - 0.01 * Nx.sin(angle), i + 1}
        end

      Nx.sum(angle)
    end)
  end

  defn small(rate, start, opts \\ []) do
    value_and_grad(rate, fn rate ->
      {x, _, _} =
        while {x = start, rate, i = 0}, i < opts[:steps] do
          {0.99 * x + 0.01 * Nx.cos(rate * x), rate, i + 1}
        end

      Nx.sum(x)
    end)
  end

  defn newton(squares) do
    value_and_grad(squares, fn squares ->
      {root, _} =
        while {root = squares, squares}, Nx.reduce_max(Nx.abs(root * root - squares)) > 1.0e-3 do
          {(root + squares / root) / 2, squares}
        end

      Nx.sum(root)
    end)
  end
end

client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))
only = System.get_env("ONLY", "") |> String.split(",", trim: true)

unless client == :evaluator, do: Nx.default_backend({EXLA.Backend, client: client})

random = fn shape, seed, scale ->
  Nx.Random.key(seed) |> Nx.Random.normal(0.0, scale, shape: shape, type: :f32) |> elem(0)
end

# {name, function, arguments} for the compiled clients and for the evaluator,
# which gets sizes it can run in seconds.
cases =
  if client == :evaluator do
    [
      {"rnn 16 steps, batch 8, hidden 16", &Shapes.rnn/3,
       [random.({16, 16}, 1, 0.2), random.({16, 8, 16}, 2, 1.0), random.({8, 16}, 3, 1.0)]},
      {"euler 50 steps, 1,000 angles", &Shapes.euler(&1, steps: 50), [random.({1000}, 1, 1.0)]},
      {"small 100 steps, 16 values", &Shapes.small(&1, &2, steps: 100),
       [random.({16}, 1, 1.0), random.({16}, 2, 1.0)]},
      {"newton, 1,000 values", &Shapes.newton/1, [Nx.add(Nx.abs(random.({1000}, 1, 100.0)), 1)]}
    ]
  else
    [
      {"rnn 32 steps, batch 1,024, hidden 512", &Shapes.rnn/3,
       [random.({512, 512}, 1, 0.04), random.({32, 1024, 512}, 2, 1.0), random.({1024, 512}, 3, 1.0)]},
      {"rnn 128 steps, batch 64, hidden 256", &Shapes.rnn/3,
       [random.({256, 256}, 1, 0.06), random.({128, 64, 256}, 2, 1.0), random.({64, 256}, 3, 1.0)]},
      {"euler 64 steps, 500,000 angles", &Shapes.euler(&1, steps: 64),
       [random.({500_000}, 1, 1.0)]},
      {"small 300 steps, 16 values", &Shapes.small(&1, &2, steps: 300),
       [random.({16}, 1, 1.0), random.({16}, 2, 1.0)]},
      {"newton, 1,000,000 values", &Shapes.newton/1,
       [Nx.add(Nx.abs(random.({1_000_000}, 1, 100.0)), 1)]}
    ]
  end

megabytes = &Float.round(&1 / 1.0e6, 1)

for {name, function, arguments} <- cases, only == [] or Enum.any?(only, &String.starts_with?(name, &1)) do
  {memory, run} =
    if client == :evaluator do
      {nil, Nx.Defn.jit(function, compiler: Nx.Defn.Evaluator)}
    else
      executable = EXLA.to_executable(function, arguments, client: client)
      {EXLA.Executable.memory_stats(executable).temp_size_in_bytes, EXLA.jit(function, client: client)}
    end

  {value, grad} = apply(run, arguments)

  times =
    for _ <- 1..5 do
      elem(:timer.tc(fn -> apply(run, arguments) |> elem(1) |> Nx.sum() |> Nx.to_number() end), 0)
    end

  time = times |> Enum.sort() |> Enum.at(2) |> Kernel./(1000) |> Float.round(2)
  memory = if memory, do: "#{megabytes.(memory)} MB, ", else: ""

  IO.puts(
    "#{name}: #{memory}#{time} ms, value #{Nx.to_number(value)}, gradient sums to #{Nx.to_number(Nx.sum(grad))}"
  )
end
