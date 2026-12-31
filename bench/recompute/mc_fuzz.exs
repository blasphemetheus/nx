# Random programs: the gradient with the plan against the plain gradient.
# Usage: mix run mc_fuzz.exs [PROGRAMS] [FIRST_SEED]
# Env: BENCH_CLIENT (host|cuda)
#
# A program is a list of instructions over a list of live tensors of shape
# {6, 4}, which starts as the input alone. The weights are four 4x4
# matrices, stacked in one tensor or in a tuple. Each program is run with
# every list of options below under the evaluator and under EXLA.
defmodule Fuzz do
  @unary [:tanh, :sin, :cos, :sigmoid, :negate, :exp_small, :square, :relu, :erf]
  @binary [:add, :subtract, :multiply, :max]

  def program(seed) do
    :rand.seed(:exsss, {seed, 17, 4242})
    length = 3 + :rand.uniform(10)

    {instructions, live} =
      Enum.map_reduce(1..length, 1, fn _, live ->
        pick = fn -> :rand.uniform(live) - 1 end

        instruction =
          case :rand.uniform(10) do
            n when n <= 3 -> {:dot, pick.(), :rand.uniform(4) - 1}
            n when n <= 6 -> {:unary, Enum.random(@unary), pick.()}
            n when n <= 8 -> {:binary, Enum.random(@binary), pick.(), pick.()}
            9 -> {:scale, pick.(), :rand.uniform(4) - 1}
            10 -> {:gram, pick.(), pick.()}
          end

        {instruction, live + 1}
      end)

    outputs = for _ <- 1..:rand.uniform(3), do: :rand.uniform(live) - 1
    %{instructions: instructions, outputs: Enum.uniq(outputs), stacked: :rand.uniform(2) == 1}
  end

  def run(program, x, weights) do
    weight = fn i -> if program.stacked, do: weights[i], else: elem(weights, i) end

    live =
      Enum.reduce(program.instructions, [x], fn instruction, live ->
        at = &Enum.at(live, &1)

        new =
          case instruction do
            {:dot, a, i} -> Nx.dot(at.(a), weight.(i))
            {:unary, :exp_small, a} -> Nx.exp(Nx.multiply(Nx.tanh(at.(a)), 0.5))
            {:unary, :square, a} -> Nx.multiply(at.(a), at.(a))
            {:unary, :relu, a} -> Nx.max(at.(a), 0)
            {:unary, op, a} -> apply(Nx, op, [at.(a)])
            {:binary, op, a, b} -> apply(Nx, op, [at.(a), at.(b)])
            # A row computed from a weight, broadcast over the batch.
            {:scale, a, i} -> Nx.multiply(at.(a), Nx.tanh(Nx.sum(weight.(i), axes: [0])))
            # A product of two activations, as a layer's weight gradient is.
            {:gram, a, b} -> Nx.dot(at.(a), Nx.tanh(Nx.dot(Nx.transpose(at.(a)), at.(b))))
          end

        live ++ [new]
      end)

    program.outputs
    |> Enum.map(&Nx.mean(Nx.tanh(Enum.at(live, &1))))
    |> Enum.reduce(&Nx.add/2)
  end
end

[programs, first] =
  case System.argv() do
    [] -> [200, 1]
    [programs] -> [String.to_integer(programs), 1]
    [programs, first] -> [String.to_integer(programs), String.to_integer(first)]
  end

client = String.to_atom(System.get_env("BENCH_CLIENT", "host"))

options = [
  true,
  [memory_budget: 0],
  [recompute_price: 0.003, memory_budget: 0],
  [recompute_price: 0, copies: :per_reader],
  [recompute_price: 0.003, whole_recomputations: true],
  [copies: :shared, memory_budget: 0, mark_gradients: true, mark_value: true],
  [recompute_price: 1.0e9]
]

compilers = [
  evaluator: [compiler: Nx.Defn.Evaluator],
  exla: [compiler: EXLA, client: client],
  exla_all_kinds: [compiler: EXLA, client: client, release_early: [:marks, :products, :outputs]]
]

x = Nx.Random.key(1) |> Nx.Random.normal(0.0, 1.0, shape: {6, 4}, type: :f32) |> elem(0)
stacked = Nx.Random.key(2) |> Nx.Random.normal(0.0, 0.5, shape: {4, 4, 4}, type: :f32) |> elem(0)

{failures, worst, barriers} =
  for seed <- first..(first + programs - 1), reduce: {[], 0.0, 0} do
    {failures, worst, barriers} ->
      program = Fuzz.program(seed)
      weights = if program.stacked, do: stacked, else: List.to_tuple(for i <- 0..3, do: stacked[i])
      step = fn weights, x -> Nx.Defn.value_and_grad(weights, &Fuzz.run(program, x, &1)) end
      flatten = fn {value, grads} -> [value | if(is_tuple(grads), do: Tuple.to_list(grads), else: [grads])] end

      planned_barriers =
        Nx.Defn.jit(step, compiler: Nx.Defn.Debug, recompute: [memory_budget: 0]).(weights, x)
        |> inspect(limit: :infinity)
        |> String.split("barrier")
        |> length()
        |> Kernel.-(1)

      {failures, worst} =
        for {name, compiler} <- compilers, reduce: {failures, worst} do
          {failures, worst} ->
            plain = flatten.(Nx.Defn.jit(step, compiler).(weights, x))

            for recompute <- options, reduce: {failures, worst} do
              {failures, worst} ->
                try do
                  planned = flatten.(Nx.Defn.jit(step, compiler ++ [recompute: recompute]).(weights, x))

                  error =
                    Enum.zip_with(plain, planned, fn a, b ->
                      scale = a |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
                      diff = Nx.subtract(a, b) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
                      if is_number(diff) and is_number(scale), do: diff / max(scale, 1.0e-3), else: :nan
                    end)
                    |> Enum.max_by(&if(&1 == :nan, do: 1.0e30, else: &1))

                  if error == :nan or error > 1.0e-3,
                    do: {[{seed, name, recompute, error} | failures], worst},
                    else: {failures, max(worst, error)}
                rescue
                  exception ->
                    {[{seed, name, recompute, Exception.message(exception) |> String.slice(0, 200)} | failures], worst}
                end
            end
        end

      {failures, worst, barriers + planned_barriers}
  end

IO.puts("#{programs} programs from seed #{first}, #{length(options)} lists of options, #{length(compilers)} compilers, client #{client}")
IO.puts("barriers in the plans with a budget of zero: #{barriers}")
IO.puts("largest difference from plain among those that pass, relative: #{worst}")
IO.puts("failures: #{length(failures)}")
for failure <- failures |> Enum.reverse() |> Enum.take(20), do: IO.inspect(failure)
