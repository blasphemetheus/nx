defmodule EXLA.Defn.Recompute do
  @moduledoc false

  # A function compiled with the `:recompute` option has every gradient in
  # it keep only the results `Nx.Defn.Recompute` selects:
  #
  #     EXLA.jit(&train_step/2, recompute: true)
  #     EXLA.jit(&train_step/2, recompute: [memory_budget: 500_000_000])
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

  The candidates are listed for the last gradient `function` takes, which
  for a gradient of a gradient is the outer one. Every gradient in
  `function` is planned with the options found.
  """
  def search(function, args, options \\ []) do
    {search, options} = Keyword.split(options, @search)
    templates = Enum.map(args, &Nx.to_template/1)

    {_, found} =
      EXLA.Defn.LockedCache.run({__MODULE__, function, templates, search, options}, fn ->
        Nx.Defn.Recompute.traced()
        Nx.Defn.jit_apply(function, templates, compiler: Nx.Defn.Debug, recompute: :trace)

        {value, gradients} =
          case Nx.Defn.Recompute.traced() do
            [last | _] -> last
            [] -> raise ArgumentError, "the function given to search/3 takes no gradient"
          end

        measure = fn recompute ->
          executable = EXLA.to_executable(function, templates, [recompute: recompute] ++ options)
          EXLA.Executable.memory_stats(executable).temp_size_in_bytes
        end

        {nil, Nx.Defn.Recompute.search(value, gradients, [measure: measure] ++ search)}
      end)

    found
  end
end
