defmodule EXLA.Defn.Recompute do
  @moduledoc false

  # A function compiled with the `:recompute` option has every gradient in
  # it keep only the results `Nx.Defn.Recompute` selects. Which plan takes
  # the least memory is not known without compiling it, so `true` measures
  # some when the function is compiled and keeps the best, or the plain
  # gradient if no plan takes less:
  #
  #     EXLA.jit(&train_step/2, recompute: true)
  #     EXLA.jit(&train_step/2, recompute: {:search, memory_budget: 500_000_000})
  #
  # A list of options is one plan for every gradient. The function is
  # compiled with it and with the plain gradients, and what takes less
  # memory is kept:
  #
  #     EXLA.jit(&train_step/2, recompute: [memory_budget: 500_000_000])
  #
  # A plan for each gradient is compiled as it is:
  #
  #     EXLA.jit(&train_step/2, recompute: {:each, [[], false]})

  @search [:memory_budget, :memory_slack, :max_measured, :starts]

  @doc """
  Finds the `:recompute` options with which `function` takes the least
  memory for `args`, which may be templates.

  It is the search of `recompute: true`, with its result returned in place
  of the compiled function. Each candidate is compiled and not run.
  `options` are compiler options, and the options of
  `Nx.Defn.Recompute.search/3` other than `:measure` and `:time`. The
  result is kept for the next compilation of the same function with the
  same shapes and options.

  A function that takes several gradients is searched one gradient after
  the other, in the order of `Nx.Defn.Recompute.gradients/1`, each with the options found for the
  ones before it and the default plan for the ones after. A gradient whose
  best plan takes no less than the plain gradient is left plain, which is
  `false` in place of its options. The `:options` of the result are
  `{:each, options}`, with one entry for each gradient, `:searches` has
  the result of each search, and `:memory` is what the function takes
  with those options.
  """
  def search(function, args, options \\ []) do
    {search, options} = Keyword.split(options, @search)
    templates = Enum.map(args, &Nx.to_template/1)
    compiler = [compiler: EXLA, recompute: {:search, search}, module_compilation: :recompute]

    found =
      try do
        Nx.Defn.jit_apply(function, templates, compiler ++ options)
      catch
        {:recompute, found} -> found
      end

    if found.searches == [],
      do: raise(ArgumentError, "the function given to search/3 takes no gradient")

    found
  end

  @doc false
  # The search, from inside the compilation of a function: `fun` traces it
  # for `vars`, and `options` are those of the compilation.
  def __search__(key, args_key, vars, fun, search, options) do
    options = Keyword.drop(options, [:recompute, :module_compilation])

    {_, found} =
      EXLA.Defn.LockedCache.run({__MODULE__, key, args_key, search, options}, fn ->
        # The function is traced once, and each candidate is a plan of the
        # gradients found in it.
        expr = fun.(vars)
        traced = Nx.Defn.Recompute.gradients(expr)

        measure = &measure(key, vars, expr, &1, options)

        {each, memory, searches} =
          traced
          |> Enum.with_index()
          |> Enum.reduce({List.duplicate([], length(traced)), nil, []}, fn
            {{value, gradients}, index}, {each, _memory, searches} ->
              measure = &measure.(List.replace_at(each, index, &1))

              found =
                Nx.Defn.Recompute.search(
                  value,
                  gradients,
                  [measure: measure, compiler: EXLA] ++ search
                )

              plain = measure.(false)

              {options, memory} =
                if plain <= found.memory, do: {false, plain}, else: {found.options, found.memory}

              {List.replace_at(each, index, options), memory, [found | searches]}
          end)

        {nil, %{options: {:each, each}, memory: memory, searches: Enum.reverse(searches)}}
      end)

    found
  end

  @doc false
  # One plan for every gradient of a function, from inside its compilation.
  # The function is compiled with the plan and with its gradients left as
  # they are, and what takes less memory is returned as `{:each, options}`.
  def __guard__(key, args_key, vars, fun, plan, options) do
    options = Keyword.drop(options, [:recompute, :module_compilation])

    {_, kept} =
      EXLA.Defn.LockedCache.run({__MODULE__, :guard, key, args_key, plan, options}, fn ->
        expr = fun.(vars)
        count = length(Nx.Defn.Recompute.gradients(expr))
        plain = List.duplicate(false, count)
        planned = List.duplicate(plan, count)

        kept =
          if count == 0 or
               measure(key, vars, expr, plain, options) <=
                 measure(key, vars, expr, planned, options),
             do: plain,
             else: planned

        {nil, {:each, kept}}
      end)

    kept
  end

  # The memory the function takes with a plan for each gradient. It is
  # compiled and not run.
  defp measure(key, vars, expr, each, options) do
    candidate = [recompute: {:each, each}, module_compilation: :to_executable]

    planned =
      Nx.Defn.Recompute.apply(expr, {:each, each},
        early: EXLA.__early__(options),
        again: false,
        compiler: EXLA
      )

    executable =
      try do
        EXLA.Defn.__compile__(key, vars, fn _vars -> planned end, candidate ++ options)
      catch
        {:executable, executable} -> executable
      end

    EXLA.Executable.memory_stats(executable).temp_size_in_bytes
  end
end
