defmodule EXLA.Defn.Recompute do
  @moduledoc false

  # A function compiled with the `:recompute` option has every gradient in
  # it keep only the results `Nx.Defn.Recompute` selects:
  #
  #     EXLA.jit(&train_step/2, recompute: true)
  #     EXLA.jit(&train_step/2, recompute: [memory_budget: 500_000_000])
  #     EXLA.jit(&train_step/2, recompute: {:each, [[], [memory_budget: 0]]})
  #
  # Which plan takes the least memory is not known without compiling it, so
  # `search/3` measures some and returns the options of the best:
  #
  #     found = EXLA.Defn.Recompute.search(&train_step/2, [params, batch])
  #     EXLA.jit(&train_step/2, recompute: found.options)

  @search [:memory_budget, :memory_slack, :max_measured, :starts]

  @doc """
  Finds the `:recompute` options with which `function` takes the least
  memory for `args`, which may be templates.

  Each candidate is compiled and not run. `options` are compiler options,
  and the options of `Nx.Defn.Recompute.search/3` other than `:measure`
  and `:time`. The result is the one of that function. It is kept for the
  next call with the same function, shapes and options.

  A function that takes several gradients is searched one gradient after
  the other, in the order they start, each with the options found for the
  ones before it and no option for the ones after. The `:options` of the
  result are `{:each, options}`, with one list for each gradient, and
  `:searches` has the result of each search.
  """
  def search(function, args, options \\ []) do
    {search, options} = Keyword.split(options, @search)
    templates = Enum.map(args, &Nx.to_template/1)

    {_, found} =
      EXLA.Defn.LockedCache.run({__MODULE__, function, templates, search, options}, fn ->
        Nx.Defn.Recompute.traced()
        Nx.Defn.jit_apply(function, templates, compiler: Nx.Defn.Debug, recompute: :trace)

        traced = Nx.Defn.Recompute.traced()

        if traced == [],
          do: raise(ArgumentError, "the function given to search/3 takes no gradient")

        measure = fn each ->
          recompute = [recompute: {:each, each}]
          executable = EXLA.to_executable(function, templates, recompute ++ options)
          EXLA.Executable.memory_stats(executable).temp_size_in_bytes
        end

        {each, searches} =
          traced
          |> Enum.with_index()
          |> Enum.reduce({List.duplicate([], length(traced)), []}, fn
            {{value, gradients}, index}, {each, searches} ->
              measure = &measure.(List.replace_at(each, index, &1))
              found = Nx.Defn.Recompute.search(value, gradients, [measure: measure] ++ search)
              {List.replace_at(each, index, found.options), [found | searches]}
          end)

        {nil,
         %{options: {:each, each}, memory: hd(searches).memory, searches: Enum.reverse(searches)}}
      end)

    found
  end
end
