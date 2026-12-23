defmodule Nx.Defn.Recompute do
  @moduledoc false

  # Chooses which results of a function the gradient should keep and which
  # it should compute again.
  #
  # The gradient reads results of the function it differentiates. Each of
  # those is kept from the moment the function computes it until the gradient
  # reads it. A result that is cheap to compute again does not have to be
  # kept, as long as what it is computed from is kept. The smallest set of
  # results to keep is a minimum cut:
  #
  #   * the source is connected to the inputs of the function and to every
  #     operation that must not run twice
  #   * every operation of the gradient is connected to the sink
  #   * cutting a result costs its size in bytes, and an input costs nothing
  #     because it is in memory anyway
  #
  # This follows the partitioner of functorch's AOTAutograd. There the size
  # is counted twice for a result that is not an input, since the goal is to
  # move less memory. Here the goal is to hold less.

  import Nx.Defn, only: [deftransform: 2]

  alias Nx.Defn.{Composite, Expr, Tree}
  alias Nx.Tensor, as: T

  @unary [:exp, :expm1, :log, :log1p, :sigmoid, :cos, :sin, :tan, :cosh, :sinh, :tanh] ++
           [:acos, :asin, :atan, :acosh, :asinh, :atanh, :sqrt, :rsqrt, :cbrt, :erf, :erfc] ++
           [:erf_inv, :negate, :abs, :sign, :floor, :ceil, :round, :bitwise_not, :conjugate] ++
           [:real, :imag, :is_nan, :is_infinity, :logical_not, :as_type]

  @binary [:add, :subtract, :multiply, :divide, :pow, :remainder, :atan2, :min, :max] ++
            [:quotient, :bitwise_and, :bitwise_or, :bitwise_xor, :left_shift, :right_shift] ++
            [:equal, :not_equal, :greater, :less, :greater_equal, :less_equal] ++
            [:logical_and, :logical_or, :logical_xor, :select, :clip]

  @reductions [:sum, :product, :reduce_max, :reduce_min, :all, :any]

  # Operations that only rearrange or repeat their operand.
  @views [:reshape, :squeeze, :transpose, :broadcast, :slice, :elem, :metadata]
  @inputs [:parameter, :constant, :tensor]

  # Operations that run once whatever the mode: the expensive ones and the
  # ones with their own scope or a side effect.
  @scoped [:while, :cond, :block, :fun, :io_call, :runtime_call, :optional, :token, :attach_token]
  @never [:dot, :conv | @scoped]

  @doc """
  Computes the value and the gradient of `fun` as `Nx.Defn.value_and_grad/2`
  does, and keeps only the results the minimum cut selects. The gradient
  computes the others again.

  See `plan/3` for the options.
  """
  def value_and_grad(var_or_vars, fun, opts \\ []) when is_function(fun, 1) do
    Nx.Defn.jit_apply(
      fn var_or_vars ->
        {value, gradients} = trace(var_or_vars, fun)
        {value, recompute(value, gradients, opts)}
      end,
      [var_or_vars],
      on_conflict: :reuse
    )
  end

  @doc """
  Returns the value and the gradient of `fun` as expressions with the seed
  of the gradient marked, for `plan/3`, `candidates/3` and `search/3`.

  It is to be called while a function is traced, such as inside
  `Nx.Defn.debug_expr/1`.
  """
  def trace(var_or_vars, fun) when is_function(fun, 1) do
    seed = &Expr.metadata(&1, %{__MODULE__ => :seed})
    Nx.Defn.Grad.transform(var_or_vars, fun, & &1, seed)
  end

  @doc """
  Marks `tensor` as a result `value_and_grad/3` never computes again.

  If the gradient needs it, or anything computed from it, it is kept. Has
  no effect outside of `value_and_grad/3`.
  """
  deftransform keep(tensor), do: tag(tensor, :keep)

  @doc """
  Marks `tensor` as a result `value_and_grad/3` never keeps.

  If the gradient needs it, it is computed again from the results that are
  kept, whatever the mode or the price say about its operation. The results
  computed from it may still be kept in its place. Has no
  effect outside of `value_and_grad/3`, nor on an operation with a scope or
  a side effect, which runs once.

      # Keeps the result of every second layer
      Enum.reduce(0..7, x, fn i, x ->
        h = Nx.dot(x, w[i])
        h = if rem(i, 2) == 1, do: h, else: Nx.Defn.Recompute.recompute(h)
        Nx.max(h, 0)
      end)

  """
  deftransform recompute(tensor), do: tag(tensor, :recompute)

  defp tag(%T{data: %Expr{}} = tensor, tag), do: Expr.metadata(tensor, %{__MODULE__ => tag})
  defp tag(%T{} = tensor, _tag), do: tensor

  @doc """
  Plans the gradient of `value` given the expressions of its `gradients`,
  which were built from `value`.

  Returns a map with:

    * `:read` - the results the operations that depend on the incoming
      gradient read from the rest of the expression
    * `:keep` - the results to keep so that everything else in `:read` can
      be computed again
    * `:read_bytes` and `:keep_bytes` - their sizes
    * `:estimated_peak` - an estimate, in bytes, of the most memory the
      results of the function take while the gradient runs

  The operations that depend on the incoming gradient are the ones computed
  from the seed `value_and_grad/3` marks. Without a marked seed, they are
  all the operations that `value` is not computed from.

  ## Options

    * `:mode` - `:conservative` computes again only element-wise operations
      and reductions. `:aggressive` computes again everything but `dot`,
      `conv` and operations with a scope or a side effect. Defaults to
      `:conservative`.

  The following are off by default and exist to be measured:

    * `:recompute_price` - a number that replaces `:mode`. Computing a
      result again costs this price times the work of the operation in
      bytes moved, where keeping it costs its size. `0` keeps only the
      inputs, and a large price keeps everything the gradient reads. Only
      operations with a scope or a side effect are never computed again.

    * `:merged_keep_cost` - a number, or `:infinity`, that multiplies the
      cost of keeping the result of an element-wise operation or of a
      reduction. A compiler usually merges such an operation into the one
      that reads it, so its result is not in memory to begin with, and
      keeping it adds a buffer and undoes the merge. `:infinity` never
      keeps one. Defaults to `1`.

    * `:whole_recomputations` - when `true`, the result of an element-wise
      operation or of a reduction is kept only if the operation reads the
      result of a `dot` or `conv`. A recomputation then starts from results
      a compiler has in memory anyway and covers the whole chain after
      them, which the compiler can merge into the operation that reads the
      end of it. Stopping halfway leaves a piece it runs on its own.
      Defaults to `false`.

    * `:copies` - `:shared` makes one copy of a result computed again,
      which every operation of the gradient that needs it reads. The copy
      runs for the first of them and is held for the others.
      `:per_reader` makes one copy for each of them, so nothing is held
      and the work is repeated. `:auto` shares the copies of `dot` and
      `conv` and makes one copy per reader of everything else. Defaults to
      `:shared`, and to `:auto` with a `:memory_budget`, whose estimate
      takes an element-wise result computed again to be held by no one.

    * `:memory_budget` - a number of bytes. After the cut, kept results
      are dropped one at a time until `:estimated_peak` fits, or until no
      single drop lowers it. Results marked with `keep/1` and those of
      operations with a scope or a side effect are never dropped. The
      estimate counts the kept results and the results of operations such
      as `dot` that are computed again, each for as long as the gradient
      needs it, taking the gradient to read the function from its last
      operation to its first. It does not count the gradient's own
      results, so the program takes more than the budget.
    * `:budget_order` - which kept result `:memory_budget` drops next.
      `:estimate`, the default, drops the one that lowers the estimate
      most, which on a stack of layers is a run of the first ones.
      `:spread` drops, among those that lower the estimate, the one that
      leaves the least to compute again at any one point of the gradient,
      which on a stack of layers is every second one.
    * `:tie_value` - makes the gradient wait for the value of the function,
      by a barrier around the first operations of the gradient. A compiler
      may otherwise compute the value last and hold what it reads until
      then. Defaults to `false`.
    * `:tie_gradients` - makes each operation of the gradient wait for the
      `dot`s that read the same operand and give a smaller result, such as
      the gradient of the weights of a layer, so that they run first and
      what they read is released. Defaults to `false`.

    * `:ban_materialized_backward` - keeps a result that an operation of
      the gradient reads and cannot be merged with, such as a `dot`
    * `:ban_reductions` - keeps a result under a quarter of the size of its
      operands
    * `:recompute_views` - in `:conservative` mode, also computes again
      reshapes, transposes, broadcasts and slices
    * `:distance_weight` - multiplies the cost of keeping a result by this
      factor for each operation between it and the gradient, up to 100

  """
  def plan(value, gradients, opts \\ []) do
    plan = cut(value, gradients, opts)

    # The results of the function the gradient computes again.
    again =
      plan.read
      |> Map.values()
      |> Enum.reduce(%{}, &computed_again(&1, plan.keep, &2))
      |> Map.values()
      |> Enum.filter(&is_map_key(plan.forward, &1.data.id))

    %{
      read: Map.values(plan.read),
      keep: Map.values(plan.keep),
      again: again,
      read_bytes: plan.read |> Map.values() |> Enum.map(&bytes/1) |> Enum.sum(),
      keep_bytes: plan.keep |> Map.values() |> Enum.map(&bytes/1) |> Enum.sum(),
      again_work: again |> Enum.map(&work/1) |> Enum.sum(),
      estimated_peak: plan.estimated_peak
    }
  end

  @doc """
  Lists options for `value_and_grad/3` worth measuring, each with the
  estimate of its plan, from the lowest estimate to the highest.

  The estimate of `:memory_budget` does not see what a compiler merges nor
  the order it runs operations in, and which order of drops, which copies
  and which ties take the least memory differs from one function and one
  compiler to the next. This lists the plans the budget goes through on
  its way down, for each order of drops, with each choice of copies and of
  ties. `search/3` compiles them and keeps the best.

  `value` and `gradients` are as in `plan/3`. `opts` are options of `plan/3`
  that every candidate starts from, and `:budget_orders`, the orders of
  drops to list, which defaults to `[:estimate, :spread]`.
  """
  def candidates(value, gradients, opts \\ []),
    do: value |> levels(gradients, opts) |> Enum.concat()

  # The candidates in groups of about one estimate, lowest first.
  defp levels(value, gradients, opts) do
    {orders, opts} = Keyword.pop(opts, :budget_orders, [:estimate, :spread])
    searches = for order <- orders, do: [budget_order: order]

    variants =
      for copies <- [:auto, :shared],
          ties <- [[tie_value: true, tie_gradients: true], [tie_value: true], []],
          do: [copies: copies] ++ ties

    for {search, search_index} <- Enum.with_index(searches),
        {stop, keep} <- stops(value, gradients, opts ++ search),
        {variant, variant_index} <- Enum.with_index(variants) do
      # Estimates within a twentieth of each other are taken to be the same,
      # so that every variant of the lowest ones comes before the next.
      level = if stop > 0, do: round(:math.log(stop) / :math.log(1.05)), else: 0
      options = opts ++ [memory_budget: stop] ++ search ++ variant

      {{level, variant_index, search_index}, {Enum.sort(Map.keys(keep)), variant},
       {options, stop}}
    end
    |> Enum.sort_by(&elem(&1, 0))
    # Two orders of drops that keep the same results give the same gradient.
    |> Enum.uniq_by(&elem(&1, 1))
    |> Enum.chunk_by(fn {{level, _variant, _search}, _kept, _candidate} -> level end)
    |> Enum.map(fn level -> Enum.map(level, &elem(&1, 2)) end)
  end

  # The estimates a budget of zero goes through with what is kept at each,
  # each estimate at least a twentieth under the one before it. A budget
  # equal to one of them stops there.
  defp stops(value, gradients, opts) do
    [first | rest] = cut(value, gradients, opts ++ [memory_budget: 0]).budget_stops

    rest
    |> Enum.reduce([first], fn {stop, _keep} = next, [{last, _last_keep} | _] = stops ->
      if stop <= last * 0.95, do: [next | stops], else: stops
    end)
    |> Enum.reverse()
  end

  @doc """
  Finds the options for `value_and_grad/3` that take the least memory, or
  the fastest that fit a budget, by measuring.

  It lists the candidates of `candidates/3` for `value` and `gradients`,
  which are as in `plan/3` and come from `trace/2`, and calls `:measure`
  with the options of each, lowest estimate first. `:measure` returns the
  bytes the gradient takes with those options, which for a compiler that
  reports the memory of a program means compiling it:

      {value, gradients} =
        Nx.Defn.debug_expr(fn w, x -> Nx.Defn.Recompute.trace(w, &loss(&1, x)) end).(w, x)

      measure = fn options ->
        gradient = fn w, x -> Nx.Defn.Recompute.value_and_grad(w, &loss(&1, x), options) end
        executable = EXLA.to_executable(gradient, [w, x])
        EXLA.Executable.memory_stats(executable).temp_size_in_bytes
      end

      found = Nx.Defn.Recompute.search(value, gradients, measure: measure)
      Nx.Defn.Recompute.value_and_grad(w, &loss(&1, x), found.options)

  ## Options

    * `:measure` - required, as above. It may return `{bytes, time}` in
      place of the bytes, with the time the gradient takes in any unit,
      which means running it.
    * `:memory_budget` - a number of bytes. The candidates are then
      measured from the highest estimate that fits, which computes the
      least again, towards the lowest, until one is measured to fit. Of
      those measured to fit, the fastest is kept. Without a budget, or
      when none fits, the fastest of those within `:memory_slack` of the
      least memory is kept.
    * `:memory_slack` - a fraction of the least memory measured. Defaults
      to `0.05`.
    * `:max_measured` - how many candidates to measure. Defaults to `8`.

  Any other option is one of `plan/3` that every candidate starts from.

  When `:measure` returns no time, the fastest is taken to be the candidate
  that computes the least again, by the count of `plan/3`. That count does
  not see what the ties cost.

  Returns a map with the `:options` to pass to `value_and_grad/3`, the
  `:memory` and the `:time` measured for them, and `:measured`, a list of
  `{options, estimate, memory, time}` for every candidate measured. The
  time is `nil` when `:measure` returned none.
  """
  def search(value, gradients, opts) do
    {measure, opts} = Keyword.pop!(opts, :measure)
    {budget, opts} = Keyword.pop(opts, :memory_budget)
    {slack, opts} = Keyword.pop(opts, :memory_slack, 0.05)
    {max_measured, opts} = Keyword.pop(opts, :max_measured, 8)

    measure = fn {options, estimate} ->
      case measure.(options) do
        {memory, time} -> {options, estimate, memory, time}
        memory -> {options, estimate, memory, nil}
      end
    end

    levels = levels(value, gradients, opts)

    # The plans estimated to fit, from the one that computes the least again.
    estimated_to_fit =
      levels
      |> Enum.reverse()
      |> Enum.drop_while(fn [{_options, estimate} | _] -> !budget or estimate > budget end)

    measured =
      if estimated_to_fit == [],
        do: levels |> Enum.concat() |> Enum.take(max_measured) |> Enum.map(measure),
        else: measure_down(estimated_to_fit, max_measured, budget, measure)

    least = measured |> Enum.map(&elem(&1, 2)) |> Enum.min()
    fits = if budget && least <= budget, do: budget, else: least * (1 + slack)

    {options, _estimate, memory, time} =
      measured
      |> Enum.filter(&(elem(&1, 2) <= fits))
      |> Enum.min_by(fn {options, _estimate, memory, time} ->
        {time || plan(value, gradients, options).again_work, memory}
      end)

    %{options: options, memory: memory, time: time, measured: measured}
  end

  # Measures one group of candidates after another, from the highest
  # estimate, until one fits the budget. Two of a group are measured first,
  # those with per-reader copies and the value tied, with and without the
  # gradients tied: one of the two takes the least memory of its group on
  # every function measured so far. When one fits, the rest of the group is
  # measured for the fastest. When neither does, they say by how much the
  # estimate is under what is measured, and the groups that would not fit
  # by that much are passed over.
  defp measure_down([[{_options, estimate} | _] = level | rest], left, budget, measure)
       when left > 0 do
    first =
      for tie_gradients <- [true, nil],
          candidate =
            Enum.find(level, fn {options, _estimate} ->
              options[:copies] == :auto and options[:tie_value] == true and
                options[:tie_gradients] == tie_gradients
            end),
          do: candidate

    measured = first |> Enum.take(left) |> Enum.map(measure)
    least = measured |> Enum.map(&elem(&1, 2)) |> Enum.min()

    if least <= budget do
      measured ++ ((level -- first) |> Enum.take(left - length(measured)) |> Enum.map(measure))
    else
      reach = budget * estimate / least

      rest =
        case Enum.drop_while(rest, fn [{_options, next} | _] -> next > reach end) do
          [] -> Enum.take(rest, -1)
          rest -> rest
        end

      measured ++ measure_down(rest, left - length(measured), budget, measure)
    end
  end

  defp measure_down(_levels, _left, _budget, _measure), do: []

  defp computed_again(%T{data: %Expr{id: id}} = node, keep, again) do
    if is_map_key(again, id) or is_map_key(keep, id) or input?(node),
      do: again,
      else:
        Enum.reduce(operand_nodes(node), Map.put(again, id, node), &computed_again(&1, keep, &2))
  end

  defp cut(value, gradients, opts) do
    mode = Keyword.get(opts, :mode, :conservative)

    forward = Composite.reduce(value, %{}, &collect(&1, &2, %{}))
    backward = Composite.reduce(gradients, %{}, &collect(&1, &2, forward))
    tangent = tangent(backward)

    # The results some operation of the tangent reads from outside of it.
    read =
      for {_id, node} <- tangent, operand <- operand_nodes(node), reduce: %{} do
        read ->
          if is_map_key(tangent, operand.data.id) or input?(operand),
            do: read,
            else: Map.put(read, operand.data.id, operand)
      end

    needed = Enum.reduce(Map.values(read), %{}, &collect(&1, &2, %{}))

    users =
      for {_id, user} <- Map.merge(forward, backward),
          operand <- operand_nodes(user),
          reduce: %{} do
        users -> Map.update(users, operand.data.id, [user], &[user | &1])
      end

    graph = %{forward: forward, users: users}
    views? = Keyword.get(opts, :recompute_views, false)
    factor = Keyword.get(opts, :distance_weight, 1.0)
    merged_keep_cost = Keyword.get(opts, :merged_keep_cost, 1)
    whole? = Keyword.get(opts, :whole_recomputations, false)

    {distances, _memo} =
      if factor == 1.0,
        do: {%{}, nil},
        else:
          Enum.reduce(needed, {%{}, %{}}, fn {id, node}, {distances, memo} ->
            {distance, memo} = distance(node, graph, memo)
            {Map.put(distances, id, distance), memo}
          end)

    # The results marked with keep/1 and recompute/1, and the marks, which
    # stand for the result they wrap.
    {tags, marks} =
      for {id, %T{data: %Expr{op: :metadata, args: [%T{} = inner, %{__MODULE__ => tag}]}}} <-
            needed,
          tag in [:keep, :recompute],
          not input?(inner) and inner.data.op not in @scoped,
          reduce: {%{}, %{}} do
        {tags, marks} -> {Map.put(tags, inner.data.id, tag), Map.put(marks, id, tag)}
      end

    edges =
      Enum.flat_map(needed, fn {id, %T{data: %Expr{op: op}} = node} ->
        input? = input?(node)
        merged? = op in @unary or op in @binary or op in @reductions
        tag = tags[id]

        size =
          cond do
            input? ->
              0

            # An operation only the gradient uses is part of the backward
            # pass. It is not kept, what it reads is.
            not is_map_key(forward, id) ->
              :infinity

            # A mark is never kept in place of the result it wraps.
            tag == :recompute or is_map_key(marks, id) ->
              :infinity

            tag == :keep ->
              bytes(node)

            merged? and merged_keep_cost == :infinity ->
              :infinity

            merged? and whole? and not reads_unmerged?(node) ->
              :infinity

            true ->
              distance = if factor == 1.0, do: 1, else: Map.fetch!(distances, id)
              merged = if merged?, do: merged_keep_cost, else: 1
              round(bytes(node) * merged * factor ** (distance |> max(1) |> min(100)))
          end

        # The bans below are for results of the function. An operation only
        # the gradient uses runs once either way.
        banned? =
          is_map_key(forward, id) and
            ((opts[:ban_materialized_backward] == true and materialized_backward?(node, graph)) or
               (opts[:ban_reductions] == true and reduction?(node)))

        from_source =
          cond do
            input? or op in @scoped or tag == :keep ->
              [{:source, {:in, id}, :infinity}]

            tag == :recompute or is_map_key(marks, id) ->
              []

            # With a price, computing a result of the function again costs
            # the price times the work of the operation, in place of the
            # lists of operations that may or may not run again.
            is_number(opts[:recompute_price]) ->
              price =
                if is_map_key(forward, id),
                  do: round(opts[:recompute_price] * work(node)),
                  else: 0

              if price > 0, do: [{:source, {:in, id}, price}], else: []

            not banned? and (recomputable?(op, mode) or (views? and op in @views)) ->
              []

            true ->
              [{:source, {:in, id}, :infinity}]
          end

        to_sink = if is_map_key(read, id), do: [{{:out, id}, :sink, :infinity}], else: []

        from_operands =
          for operand <- operand_nodes(node), do: {{:out, operand.data.id}, {:in, id}, :infinity}

        [{{:in, id}, {:out, id}, size} | from_source ++ to_sink ++ from_operands]
      end)

    {_flow, reachable} = min_cut(edges, :source, :sink)

    keep =
      for {id, node} <- needed,
          is_map_key(reachable, {:in, id}),
          not is_map_key(reachable, {:out, id}),
          not input?(node),
          into: %{},
          do: {id, node}

    depths = Enum.reduce(Map.values(needed), %{}, &depth/2)

    steps = Enum.reduce(Map.values(tangent), %{}, &step(&1, tangent, &2))

    tangent_users =
      for {_id, user} <- tangent,
          operand <- operand_nodes(user),
          is_map_key(tangent, operand.data.id),
          reduce: %{} do
        users -> Map.update(users, operand.data.id, [user], &[user | &1])
      end

    steps = Enum.reduce(Map.values(tangent), %{}, &latest(&1, tangent_users, steps, &2))
    readers = reader_steps(tangent, steps)

    # The search of a budget estimates the peak once per kept result per
    # drop, so what does not depend on the kept results is worked out here:
    # the results from the deepest to the shallowest with their operands,
    # and what each counts for.
    order =
      needed
      |> Map.values()
      |> Enum.sort_by(&(-Map.fetch!(depths, &1.data.id)))
      |> Enum.map(&{&1.data.id, Enum.map(operand_nodes(&1), fn operand -> operand.data.id end)})

    counted =
      Map.new(needed, fn {id, node} ->
        cond do
          input?(node) -> {id, :input}
          node.data.op in @scoped -> {id, :scoped}
          merged_or_view?(node) -> {id, :merged}
          true -> {id, bytes(node)}
        end
      end)

    estimate = %{
      order: order,
      counted: counted,
      depths: depths,
      steps: Map.take(readers, Map.keys(read)),
      gradient: gradient_held(tangent, steps, readers)
    }

    {keep, stops} =
      case opts[:memory_budget] do
        nil ->
          {keep, [{estimated_peak(keep, estimate), keep}]}

        budget ->
          search = %{
            fixed: for({id, :keep} <- tags, into: %{}, do: {id, true}),
            order: Keyword.get(opts, :budget_order, :estimate)
          }

          within_budget(keep, estimated_peak(keep, estimate), budget, search, estimate)
      end

    %{
      read: read,
      keep: keep,
      tangent: tangent,
      forward: forward,
      backward: backward,
      estimated_peak: estimated_peak(keep, estimate),
      budget_stops: Enum.reverse(stops)
    }
  end

  # The number of operations between the inputs and `node`. The gradient
  # reads the results of the function from the deepest to the shallowest.
  defp depth(%T{data: %Expr{id: id}} = node, depths) do
    if is_map_key(depths, id) do
      depths
    else
      operands = operand_nodes(node)
      depths = Enum.reduce(operands, depths, &depth/2)
      deepest = operands |> Enum.map(&Map.fetch!(depths, &1.data.id)) |> Enum.max(fn -> -1 end)
      Map.put(depths, id, deepest + 1)
    end
  end

  # The step of each operation of the gradient: the number of operations
  # between the seed and it.
  defp step(%T{data: %Expr{id: id}} = node, tangent, steps) do
    if is_map_key(steps, id) do
      steps
    else
      operands = Enum.filter(operand_nodes(node), &is_map_key(tangent, &1.data.id))
      steps = Enum.reduce(operands, steps, &step(&1, tangent, &2))
      latest = operands |> Enum.map(&Map.fetch!(steps, &1.data.id)) |> Enum.max(fn -> -1 end)
      Map.put(steps, id, latest + 1)
    end
  end

  # Moves each operation a compiler merges into its reader as late as its
  # readers allow, so that one that is not computed from the seed, such as
  # the derivative of an activation, runs just before the operation that
  # reads it and not at the start. An operation that is not merged, such
  # as a `dot`, keeps its step: running it early releases what it reads.
  defp latest(%T{data: %Expr{id: id}} = node, users, steps, latest) do
    if is_map_key(latest, id) do
      latest
    else
      case if(merged_or_view?(node), do: Map.get(users, id, []), else: []) do
        [] ->
          Map.put(latest, id, Map.fetch!(steps, id))

        readers ->
          latest = Enum.reduce(readers, latest, &latest(&1, users, steps, &2))
          first = readers |> Enum.map(&Map.fetch!(latest, &1.data.id)) |> Enum.min()
          Map.put(latest, id, first - 1)
      end
    end
  end

  # The first and the last step that read each operand of the gradient.
  defp reader_steps(tangent, steps) do
    for {id, node} <- tangent, operand <- operand_nodes(node), reduce: %{} do
      readers ->
        step = Map.fetch!(steps, id)

        Map.update(readers, operand.data.id, {step, step}, fn {first, last} ->
          {min(first, step), max(last, step)}
        end)
    end
  end

  # The `dot`s and `conv`s of the gradient, each held from its step to that
  # of its last reader. One nothing reads is a result of the gradient and
  # is held to the end. The other operations of the gradient are left out:
  # counting the padding that places the gradient of one layer among the
  # weights of all of them made the end of the gradient the peak on the
  # host, where a compiler merges it.
  defp gradient_held(tangent, steps, readers) do
    for {id, node} <- tangent, node.data.op in [:dot, :conv] do
      last =
        case readers do
          %{^id => {_first, last}} -> last
          %{} -> :infinity
        end

      {Map.fetch!(steps, id), last, bytes(node)}
    end
  end

  # Drops kept results, one at a time, until the estimate fits the budget
  # or no single drop lowers it. With the `:estimate` order it drops the one
  # that lowers the estimate most each time. With the `:spread` order it
  # drops, among those that lower the estimate, the one that leaves the
  # least computed again at any one read. Ties go to the cheapest to compute
  # again, then to the one nearest the inputs.
  #
  # Returns the kept results and the estimates the search went through with
  # what was kept at each, from the last to the first.
  defp within_budget(keep, peak, budget, search, estimate),
    do: within_budget(keep, peak, [{peak, keep}], budget, search, estimate)

  defp within_budget(keep, peak, stops, budget, _search, _estimate) when peak <= budget,
    do: {keep, stops}

  defp within_budget(keep, peak, stops, budget, search, estimate) do
    next =
      for {id, node} <- keep,
          not is_map_key(search.fixed, id),
          node.data.op not in @scoped,
          {new_peak, again} = estimated_peaks(Map.delete(keep, id), estimate),
          new_peak < peak do
        first = if search.order == :spread, do: again, else: new_peak
        {first, new_peak, work(node), Map.fetch!(estimate.depths, id), id}
      end
      |> Enum.min(fn -> nil end)

    case next do
      {_first, new_peak, _work, _depth, id} ->
        keep = Map.delete(keep, id)
        within_budget(keep, new_peak, [{new_peak, keep} | stops], budget, search, estimate)

      nil ->
        {keep, stops}
    end
  end

  # An estimate of the most memory the results of the function take while
  # the gradient runs, in bytes, or `:infinity` when `keep` would have an
  # operation with a scope or a side effect run again.
  #
  # The step of an operation of the gradient is the number of operations
  # between the seed and it. A kept result is held until the last step that
  # needs it. A result computed again is held from the first step that
  # needs it to the last. A result of the gradient is held from its own
  # step to that of its last reader. Only the results of operations a
  # compiler does not merge into their reader are counted.
  #
  # Returns the estimate and the part of it that is computed again, each
  # the most at any one step.
  defp estimated_peaks(keep, estimate) do
    %{order: order, counted: counted, steps: steps, gradient: gradient} = estimate

    # The first and the last step that reach each result through results
    # that are not kept.
    spans =
      Enum.reduce(order, steps, fn {id, operands}, spans ->
        case spans do
          %{^id => {low, high}} when not is_map_key(keep, id) ->
            Enum.reduce(operands, spans, fn operand, spans ->
              Map.update(spans, operand, {low, high}, fn {other_low, other_high} ->
                {min(low, other_low), max(high, other_high)}
              end)
            end)

          %{} ->
            spans
        end
      end)

    # A merged result computed again takes nothing and is left out.
    held =
      for {id, {low, high}} <- spans,
          count = Map.fetch!(counted, id),
          count != :input,
          is_map_key(keep, id) or count != :merged do
        cond do
          # Held from the function, before the first step of the gradient.
          is_map_key(keep, id) -> {:kept, {-1, high, bytes(Map.fetch!(keep, id))}}
          count == :scoped -> :scoped
          true -> {:again, {low, high, count}}
        end
      end

    if :scoped in held do
      {:infinity, :infinity}
    else
      again = for {:again, span} <- held, do: span
      kept = for {:kept, span} <- held, do: span
      {most_at_once(kept ++ again ++ gradient), most_at_once(again)}
    end
  end

  defp estimated_peak(keep, estimate), do: keep |> estimated_peaks(estimate) |> elem(0)

  # The most `held` takes at any one step.
  defp most_at_once(held) do
    held
    |> Enum.flat_map(fn {low, _high, _bytes} -> [low] end)
    |> Enum.uniq()
    |> Enum.map(fn at ->
      Enum.sum(for {low, high, bytes} <- held, low <= at and at <= high, do: bytes)
    end)
    |> Enum.max(fn -> 0 end)
  end

  defp merged_or_view?(%T{data: %Expr{op: op}}),
    do: op in @unary or op in @binary or op in @reductions or op in @views

  # The operations computed from the marked seed. Without one, every
  # operation of the gradient.
  defp tangent(backward) do
    seeds =
      for {id, %T{data: %Expr{op: :metadata, args: [_, %{__MODULE__ => :seed}]}}} <- backward,
          into: %{},
          do: {id, true}

    if seeds == %{} do
      backward
    else
      {tangent, _memo} =
        Enum.reduce(backward, {%{}, seeds}, fn {id, node}, {tangent, memo} ->
          {depends?, memo} = depends_on_seed?(node, backward, memo)
          {if(depends?, do: Map.put(tangent, id, node), else: tangent), memo}
        end)

      tangent
    end
  end

  defp depends_on_seed?(%T{data: %Expr{id: id}} = node, backward, memo) do
    case memo do
      %{^id => depends?} ->
        {depends?, memo}

      %{} ->
        {depends?, memo} =
          Enum.reduce(operand_nodes(node), {false, memo}, fn operand, {depends?, memo} ->
            if is_map_key(backward, operand.data.id) do
              {operand_depends?, memo} = depends_on_seed?(operand, backward, memo)
              {depends? or operand_depends?, memo}
            else
              {depends?, memo}
            end
          end)

        {depends?, Map.put(memo, id, depends?)}
    end
  end

  # Rewrites the gradients so that the tangent computes again what it reads
  # and the cut does not keep. Each such result is copied once. The copy
  # reads the kept results and the inputs through a barrier shared with the
  # tangent operands of the first operation that reads it. A compiler then
  # cannot merge the copy with the original, nor run it before that
  # operation could run.
  defp recompute(value, gradients, opts) do
    default = if opts[:memory_budget], do: :auto, else: :shared
    plan = value |> cut(gradients, opts) |> Map.put(:copies, Keyword.get(opts, :copies, default))

    tangent_users =
      for {_id, user} <- plan.tangent,
          operand <- operand_nodes(user),
          is_map_key(plan.tangent, operand.data.id),
          reduce: %{} do
        users -> Map.update(users, operand.data.id, [user], &[user | &1])
      end

    plan =
      Map.merge(plan, %{
        value: value,
        tangent_users: tangent_users,
        tie_value: Keyword.get(opts, :tie_value, false),
        tie_gradients: Keyword.get(opts, :tie_gradients, false)
      })

    {gradients, _acc} =
      Composite.traverse(gradients, {%{}, %{}}, fn gradient, acc ->
        if is_map_key(plan.tangent, gradient.data.id),
          do: rewrite(gradient, plan, acc),
          else: {gradient, acc}
      end)

    gradients
  end

  # The accumulator holds the rewritten operations of the gradient and the
  # copies made so far, both by the id of the original.
  defp rewrite(%T{data: %Expr{id: id}} = node, _plan, {rewritten, _copies} = acc)
       when is_map_key(rewritten, id),
       do: {%{node | data: Map.fetch!(rewritten, id)}, acc}

  defp rewrite(%T{data: %Expr{id: id}} = node, plan, acc) do
    {in_tangent, others} =
      node |> operand_nodes() |> Enum.split_with(&is_map_key(plan.tangent, &1.data.id))

    {new_in_tangent, acc} = Enum.map_reduce(in_tangent, acc, &rewrite(&1, plan, &2))

    # With :tie_gradients, an operand also read by a `dot` whose result is
    # smaller than it, such as the gradient of the weights of a layer, is
    # read through a barrier with that result. The `dot` then runs before
    # this operation and what it reads can be released.
    {new_in_tangent, {rewritten, shared}} =
      if plan.tie_gradients and not releases?(node, plan) do
        in_tangent
        |> Enum.zip(new_in_tangent)
        |> Enum.map_reduce(acc, fn {operand, new_operand}, acc ->
          others =
            plan.tangent_users
            |> Map.get(operand.data.id, [])
            |> Enum.filter(&(&1.data.id != id and releases?(&1, plan)))
            |> Enum.filter(fn other ->
              other
              |> operand_nodes()
              |> Enum.filter(&is_map_key(plan.tangent, &1.data.id))
              |> Enum.all?(&(&1.data.id == operand.data.id))
            end)

          {new_others, acc} = Enum.map_reduce(others, acc, &rewrite(&1, plan, &2))
          {(new_others ++ [new_operand]) |> barrier() |> List.last(), acc}
        end)
      else
        {new_in_tangent, acc}
      end

    # With one copy per reader, an operation starts from no copies and
    # those it makes are not handed on. With :auto only the copies of
    # expensive operations are handed on, and the next reader takes them
    # through its own barrier like a kept result.
    copies = if plan.copies == :shared, do: shared, else: %{}
    held = if plan.copies == :auto, do: shared, else: %{}

    # The results of the function to compute again for this operation. It
    # reads them directly, or through operations only the gradient uses.
    {again, _seen} = Enum.reduce(others, {%{}, %{}}, &again(&1, plan, &2))
    again = Map.values(again)

    {leaves, _seen} = Enum.reduce(again, {%{}, %{}}, &leaves(&1, plan, {copies, held}, &2))
    {leaf_ids, leaves} = Enum.unzip(leaves)

    # The copies wait for the operands that depend on the seed.
    {new_leaves, new_in_tangent} =
      if leaves == [],
        do: {[], new_in_tangent},
        else: (leaves ++ new_in_tangent) |> barrier() |> Enum.split(length(leaves))

    copies =
      Enum.zip_reduce(leaf_ids, new_leaves, copies, fn id, new, copies ->
        Map.put(copies, id, new.data)
      end)

    {new_others, {with_others, copies}} =
      Enum.map_reduce(others, {rewritten, copies}, &rebuild(&1, plan, &2))

    {rewritten, copies} =
      case plan.copies do
        :shared ->
          {with_others, copies}

        :per_reader ->
          {rewritten, shared}

        :auto ->
          {rewritten,
           Map.merge(Map.filter(copies, fn {_id, data} -> data.op in @never end), shared)}
      end

    node = replace_operands(node, Enum.zip(in_tangent ++ others, new_in_tangent ++ new_others))

    # With :tie_value, the first operations of the gradient, which read
    # only the seed, are read through a barrier with the value of the
    # function. The value is then computed before the gradient goes on.
    node =
      if plan.tie_value and in_tangent != [] and Enum.all?(in_tangent, &constant?/1) and
           not constant?(node),
         do: [plan.value, node] |> barrier() |> List.last(),
         else: node

    {node, {Map.put(rewritten, id, node.data), copies}}
  end

  # A `dot` or `conv` of the gradient with a result smaller than an operand
  # of it that depends on the seed.
  defp releases?(%T{data: %Expr{op: op}} = node, plan) when op in [:dot, :conv] do
    node
    |> operand_nodes()
    |> Enum.any?(&(is_map_key(plan.tangent, &1.data.id) and bytes(&1) > bytes(node)))
  end

  defp releases?(_node, _plan), do: false

  defp again(%T{data: %Expr{id: id}} = node, plan, {again, seen} = acc) do
    cond do
      is_map_key(seen, id) or input?(node) or is_map_key(plan.keep, id) ->
        acc

      # An operation only the gradient uses: look at what it reads.
      is_map_key(plan.backward, id) ->
        Enum.reduce(operand_nodes(node), {again, Map.put(seen, id, true)}, &again(&1, plan, &2))

      true ->
        {Map.put(again, id, node), Map.put(seen, id, true)}
    end
  end

  # Rebuilds an operand that does not depend on the seed. A result of the
  # function is replaced by its copy, unless it is kept. An operation only
  # the gradient uses is not a copy of anything, so it reads kept results
  # directly and a compiler stays free to merge them into it.
  defp rebuild(%T{data: %Expr{id: id}} = node, plan, {rewritten, copies} = acc) do
    cond do
      is_map_key(rewritten, id) ->
        {%{node | data: Map.fetch!(rewritten, id)}, acc}

      input?(node) or is_map_key(plan.keep, id) ->
        {node, acc}

      is_map_key(plan.backward, id) ->
        operands = operand_nodes(node)

        {new_operands, {rewritten, copies}} =
          Enum.map_reduce(operands, acc, &rebuild(&1, plan, &2))

        node = replace_operands(node, Enum.zip(operands, new_operands))
        {node, {Map.put(rewritten, id, node.data), copies}}

      true ->
        {copy, copies} = copy(node, copies)
        {copy, {rewritten, copies}}
    end
  end

  # The kept results and inputs that `node` is computed from and that no
  # earlier copy reads.
  defp leaves(
         %T{data: %Expr{id: id, op: op}} = node,
         plan,
         {copies, held} = made,
         {leaves, seen} = acc
       ) do
    cond do
      is_map_key(seen, id) or is_map_key(copies, id) or op == :constant ->
        acc

      # A copy an earlier reader made and handed on.
      is_map_key(held, id) ->
        {Map.put(leaves, id, %{node | data: Map.fetch!(held, id)}), Map.put(seen, id, true)}

      input?(node) or is_map_key(plan.keep, id) ->
        {Map.put(leaves, id, node), Map.put(seen, id, true)}

      true ->
        acc = {leaves, Map.put(seen, id, true)}
        Enum.reduce(operand_nodes(node), acc, &leaves(&1, plan, made, &2))
    end
  end

  # Copies `node` down to the leaves, which are already in `copies`.
  defp copy(%T{data: %Expr{id: id, op: op}} = node, copies) do
    case copies do
      %{^id => data} ->
        {%{node | data: data}, copies}

      %{} when op == :constant ->
        {node, copies}

      %{} ->
        operands = operand_nodes(node)
        {copied, copies} = Enum.map_reduce(operands, copies, &copy/2)
        copied = replace_operands(node, Enum.zip(operands, copied))
        data = %{copied.data | id: Expr.id()}
        {%{node | data: data}, Map.put(copies, id, data)}
    end
  end

  defp replace_operands(node, replacements) do
    replacements = Map.new(replacements, fn {operand, new} -> {operand.data.id, new.data} end)

    {args, nil} =
      Tree.apply_args(node, :scope, nil, fn
        %T{data: %Expr{id: id}} = arg, nil ->
          {%{arg | data: Map.get(replacements, id, arg.data)}, nil}

        arg, nil ->
          {arg, nil}
      end)

    put_in(node.data.args, args)
  end

  # A constant, possibly broadcast or reshaped. The seed of the gradient is
  # one.
  defp constant?(%T{data: %Expr{op: :constant}}), do: true

  defp constant?(%T{data: %Expr{op: op}} = node) when op in @views or op == :as_type,
    do: Enum.all?(operand_nodes(node), &constant?/1)

  defp constant?(_node), do: false

  # Constants and tuples are left out of the barrier. A value that goes
  # through it has to be in memory, which a constant otherwise never is.
  defp barrier(tensors) do
    through? = fn %T{type: type} = tensor ->
      not constant?(tensor) and not match?({:tuple, _}, type)
    end

    barriered =
      case Enum.filter(tensors, through?) do
        [] ->
          []

        [tensor] ->
          [Expr.metadata(tensor, %{barrier: true, inspect: :barrier})]

        several ->
          several
          |> List.to_tuple()
          |> Expr.metadata(%{barrier: true, inspect: :barrier})
          |> Tuple.to_list()
      end

    {tensors, []} =
      Enum.map_reduce(tensors, barriered, fn tensor, barriered ->
        if through?.(tensor) do
          [%T{data: data} | barriered] = barriered
          {%{tensor | data: data}, barriered}
        else
          {tensor, barriered}
        end
      end)

    tensors
  end

  # An input of the function, or one wrapped in metadata, as the variables of
  # a gradient are.
  defp input?(%T{data: %Expr{op: :metadata, args: [%T{} = inner, _]}}), do: input?(inner)
  defp input?(%T{data: %Expr{op: op}}), do: op in @inputs

  defp recomputable?(op, _mode) when op in @never, do: false
  defp recomputable?(_op, :aggressive), do: true

  defp recomputable?(op, :conservative),
    do: op in @unary or op in @binary or op in @reductions or op in [:elem, :metadata]

  # Whether an operand of `node`, looking through views, is the result of an
  # operation a compiler does not merge into its reader, such as a `dot`.
  defp reads_unmerged?(node) do
    Enum.any?(operand_nodes(node), fn
      %T{data: %Expr{op: op}} = operand when op in @views -> reads_unmerged?(operand)
      %T{data: %Expr{op: op}} -> op in @never
    end)
  end

  # An operation a compiler can merge into the loop of its neighbours.
  defp fusible?(%T{data: %Expr{op: op}}),
    do: op in @unary or op in @binary or op in @reductions or op in @views

  # Whether an operation that is not part of the function and that cannot be
  # merged with `node` reads it, directly or through views. The gradient
  # then needs `node` in memory whether it is kept or computed again.
  defp materialized_backward?(%T{data: %Expr{op: op}}, _graph) when op in @views, do: false
  defp materialized_backward?(node, graph), do: materialized_backward?([node], graph, %{})

  defp materialized_backward?([], _graph, _seen), do: false

  defp materialized_backward?([%T{data: %Expr{id: id}} = node | rest], graph, seen) do
    users = if is_map_key(seen, id), do: [], else: Map.get(graph.users, id, [])

    Enum.any?(users, fn user ->
      not is_map_key(graph.forward, user.data.id) and not (fusible?(node) and fusible?(user))
    end) or
      materialized_backward?(
        Enum.filter(users, &(&1.data.op in @views)) ++ rest,
        graph,
        Map.put(seen, id, true)
      )
  end

  # An operation whose result is under a quarter of the size of its operands.
  # Keeping it costs little.
  defp reduction?(node) do
    operands = node |> operand_nodes() |> Enum.map(&bytes/1) |> Enum.sum()
    bytes(node) * 4 < operands
  end

  # How many operations of the function are between `node` and the first
  # operation outside of the function that reads it.
  defp distance(%T{data: %Expr{id: id}}, _graph, memo) when is_map_key(memo, id),
    do: {Map.fetch!(memo, id), memo}

  defp distance(%T{data: %Expr{id: id}}, graph, memo) when not is_map_key(graph.forward, id),
    do: {0, Map.put(memo, id, 0)}

  defp distance(%T{data: %Expr{id: id}}, graph, memo) do
    {distance, memo} =
      graph.users
      |> Map.get(id, [])
      |> Enum.reduce({1_000_000, memo}, fn user, {distance, memo} ->
        {user_distance, memo} = distance(user, graph, memo)
        {min(distance, user_distance + 1), memo}
      end)

    {distance, Map.put(memo, id, distance)}
  end

  # An estimate of the work of an operation, in bytes moved: what it reads
  # plus what it writes. A dot or a convolution reads its operands once for
  # each element of the result.
  defp work(%T{data: %Expr{op: :dot, args: [left, axes, _, _right, _, _]}} = node),
    do: bytes(node) * (axes |> Enum.map(&elem(left.shape, &1)) |> Enum.product())

  defp work(%T{data: %Expr{op: :conv, args: [_input, kernel, _opts]}} = node),
    do: bytes(node) * div(Tuple.product(kernel.shape), elem(kernel.shape, 0))

  defp work(node),
    do: bytes(node) + (node |> operand_nodes() |> Enum.map(&bytes/1) |> Enum.sum())

  defp bytes(%T{type: {:tuple, _}}), do: 0
  defp bytes(%T{type: {_, bits}, shape: shape}), do: div(Tuple.product(shape) * bits, 8)

  # Collects the nodes `expr` is computed from, by id, and stops at the
  # nodes in `stop`.
  defp collect(%T{data: %Expr{id: id}} = expr, nodes, stop) do
    if is_map_key(nodes, id) or is_map_key(stop, id) do
      nodes
    else
      {_args, nodes} =
        Tree.apply_args(expr, :scope, Map.put(nodes, id, expr), fn
          %T{data: %Expr{}} = arg, nodes -> {arg, collect(arg, nodes, stop)}
          arg, nodes -> {arg, nodes}
        end)

      nodes
    end
  end

  defp operand_nodes(expr) do
    {_args, operands} =
      Tree.apply_args(expr, :scope, [], fn
        %T{data: %Expr{}} = arg, operands -> {arg, [arg | operands]}
        arg, operands -> {arg, operands}
      end)

    Enum.uniq_by(operands, & &1.data.id)
  end

  @doc """
  Finds a minimum cut between `source` and `sink`.

  `edges` is a list of `{from, to, capacity}` with a non-negative integer or
  `:infinity` as the capacity. Returns the size of the cut and the vertices
  on the side of the source, as the keys of a map.
  """
  def min_cut(edges, source, sink) do
    # More than every finite capacity together, so an edge with this capacity
    # is never the one that limits a path.
    infinity = 1 + Enum.sum(for {_, _, capacity} <- edges, is_integer(capacity), do: capacity)

    {capacities, neighbours} =
      Enum.reduce(edges, {%{}, %{}}, fn {from, to, capacity}, {capacities, neighbours} ->
        capacity = if capacity == :infinity, do: infinity, else: capacity

        capacities =
          capacities
          |> Map.update({from, to}, capacity, &(&1 + capacity))
          |> Map.put_new({to, from}, 0)

        neighbours =
          neighbours
          |> Map.update(from, [to], &[to | &1])
          |> Map.update(to, [from], &[from | &1])

        {capacities, neighbours}
      end)

    neighbours = Map.new(neighbours, fn {vertex, list} -> {vertex, Enum.uniq(list)} end)
    augment(capacities, neighbours, source, sink, 0)
  end

  # Sends flow along a shortest path with room left until there is none.
  defp augment(capacities, neighbours, source, sink, flow) do
    reached = shortest_paths(capacities, neighbours, [source], %{source => nil})

    case reached do
      %{^sink => _} ->
        path = path(reached, sink, [])
        room = path |> Enum.map(&Map.fetch!(capacities, &1)) |> Enum.min()

        capacities =
          Enum.reduce(path, capacities, fn {from, to}, capacities ->
            capacities
            |> Map.update!({from, to}, &(&1 - room))
            |> Map.update!({to, from}, &(&1 + room))
          end)

        augment(capacities, neighbours, source, sink, flow + room)

      %{} ->
        {flow, reached}
    end
  end

  defp shortest_paths(_capacities, _neighbours, [], reached), do: reached

  defp shortest_paths(capacities, neighbours, frontier, reached) do
    {next, reached} =
      Enum.reduce(frontier, {[], reached}, fn from, acc ->
        Enum.reduce(Map.get(neighbours, from, []), acc, fn to, {next, reached} ->
          if not is_map_key(reached, to) and Map.fetch!(capacities, {from, to}) > 0 do
            {[to | next], Map.put(reached, to, from)}
          else
            {next, reached}
          end
        end)
      end)

    shortest_paths(capacities, neighbours, next, reached)
  end

  defp path(reached, vertex, acc) do
    case Map.fetch!(reached, vertex) do
      nil -> acc
      from -> path(reached, from, [{from, vertex} | acc])
    end
  end
end
