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

  import Kernel, except: [apply: 2, apply: 3]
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

  # The cuts search/3 starts from when the caller names none.
  @starts [[], [recompute_price: 0.003], [recompute_price: 0.003, whole_recomputations: true]]

  # What a candidate marks as early, the one expected to take the least
  # first. Both are marked unless an option says otherwise.
  @marks [[], [mark_gradients: false], [mark_value: false, mark_gradients: false]]

  @doc """
  Computes the value and the gradient of `fun` as `Nx.Defn.value_and_grad/2`
  does, and keeps only the results the minimum cut selects. The gradient
  computes the others again.

  See `plan/3` for the options.
  """
  def value_and_grad(var_or_vars, fun, opts \\ []) when is_function(fun, 1) do
    Nx.Defn.jit_apply(&transform(&1, fun, fn value -> value end, opts), [var_or_vars],
      on_conflict: :reuse
    )
  end

  @doc false
  # What `Nx.Defn.Grad.transform/3` does, with the plan of `opts`.
  def transform(to_grad, fun, transform, opts) do
    seed = &Expr.metadata(&1, %{__MODULE__ => :seed})
    {value, gradients} = Nx.Defn.Grad.transform(to_grad, &open_blocks(fun.(&1)), transform, seed)
    opts = Keyword.put_new(opts, :compiler, Nx.Defn.Compiler.current())
    planned(value, gradients, opts, Nx.Defn.Compiler.early?())
  end

  @doc false
  # What every gradient of a function compiled with the `:recompute` option
  # goes through. The gradient is left as it is, and each of its results is
  # wrapped in metadata that holds the value and the gradients it belongs
  # with. `apply/3` plans the gradient from those once the function is
  # traced, so a compiler can try several plans on one traced function.
  def mark(to_grad, fun, transform) do
    seed = &Expr.metadata(&1, %{__MODULE__ => :seed})
    {value, gradients} = Nx.Defn.Grad.transform(to_grad, &open_blocks(fun.(&1)), transform, seed)
    marked({value, gradients}, {value, gradients}, make_ref())
  end

  # Wraps the results of `current` with the gradient `ref` they belong to.
  # Each keeps its place among them, and the gradient as it was traced.
  defp marked(current, original, ref) do
    {marked, _place} =
      Composite.traverse(current, 0, fn result, place ->
        {Expr.metadata(result, %{__MODULE__ => {:result, ref, place, original}}), place + 1}
      end)

    marked
  end

  defp planned(value, gradients, opts, early?) do
    # `:auto` marks when the compiler the function is traced for acts on
    # marks.
    mark? = fn key ->
      case Keyword.get(opts, key, :auto) do
        :auto -> early?
        mark? -> mark?
      end
    end

    opts = Keyword.put(opts, :mark_gradients, mark?.(:mark_gradients))
    gradients = recompute(value, gradients, opts)

    # With a transform the value may be a container, which has no one
    # result to mark.
    {if(mark?.(:mark_value) and is_struct(value, T), do: early(value), else: value), gradients}
  end

  @doc """
  Returns the gradients of a traced function compiled with the `:recompute`
  option, as `{value, gradients}`, in the order `apply/3` takes the options
  of `{:each, options}`: the order they are met going through the result of
  the function, a gradient before the ones taken inside it.
  """
  def gradients(expr), do: expr |> found() |> Enum.map(&elem(&1, 1))

  # Each gradient with the reference its results hold.
  defp found(expr) do
    {_seen, found} = Composite.reduce(expr, {%{}, []}, &find/2)
    Enum.reverse(found)
  end

  defp find(%T{data: %Expr{id: id}}, {seen, _found} = acc) when is_map_key(seen, id), do: acc

  defp find(%T{data: %Expr{id: id}} = node, {seen, found}) do
    seen = Map.put(seen, id, true)

    case node do
      # The gradient as it was traced is gone through, whatever plan the
      # result holds now.
      %T{data: %Expr{op: :metadata, args: [_, %{__MODULE__ => {:result, ref, _, original}}]}} ->
        if List.keymember?(found, ref, 0),
          do: {seen, found},
          else: Composite.reduce(original, {seen, [{ref, original} | found]}, &find/2)

      _ ->
        {_args, acc} = Tree.apply_args(node, :all, {seen, found}, &{&1, find(&1, &2)})
        acc
    end
  end

  @doc """
  Plans the gradients of a traced function compiled with the `:recompute`
  option.

  `plan` is a list of options for every gradient, or `{:each, options}` with
  one list for each gradient in the order of `gradients/1`, where `false`
  leaves a gradient as it is and a gradient past the end of the list gets
  the default plan. The function can be planned again with another plan:
  each time the gradients are planned as they were traced.

  A gradient taken inside another one was differentiated as it was traced,
  whatever its plan.

  ## Options

    * `:early` - whether the compiler acts on results marked as early, which
      is what `:mark_value` and `:mark_gradients` default to. Defaults to
      asking the compiler the function is being traced for.

    * `:compiler` - the compiler module the plans ask what it merges, see
      the `:compiler` option of `plan/3`. Defaults to the compiler the
      function is being traced for.

    * `:again` - when `false`, the results no longer hold the gradients as
      they were traced, and the function cannot be planned again. Defaults
      to `true`.

  """
  def apply(expr, plan, opts \\ []) do
    case found(expr) do
      [] ->
        expr

      found ->
        early? = Keyword.get_lazy(opts, :early, &Nx.Defn.Compiler.early?/0)
        places = Map.new(Enum.with_index(found), fn {{ref, _original}, index} -> {ref, index} end)

        plan_of = fn ref ->
          case plan do
            {:each, each} -> Enum.at(each, Map.fetch!(places, ref), [])
            plan when is_list(plan) -> plan
          end
        end

        compiler = Keyword.get_lazy(opts, :compiler, &Nx.Defn.Compiler.current/0)

        plan_of = fn ref ->
          with plan when is_list(plan) <- plan_of.(ref),
               do: Keyword.put_new(plan, :compiler, compiler)
        end

        how = {plan_of, early?, Keyword.get(opts, :again, true)}
        {expr, _acc} = Composite.traverse(expr, {%{}, %{}}, &replan(&1, &2, how))
        expr
    end
  end

  # The accumulator holds the nodes gone through, by id, and the results of
  # each gradient planned so far, by the reference of the gradient.
  defp replan(%T{data: %Expr{id: id}}, {done, _planned} = acc, _how) when is_map_key(done, id),
    do: {Map.fetch!(done, id), acc}

  defp replan(%T{data: %Expr{id: id}} = node, {done, planned}, {plan_of, early?, again?} = how) do
    {node, {done, planned}} =
      case node do
        %T{
          data: %Expr{op: :metadata, args: [_, %{__MODULE__ => {:result, ref, place, original}}]}
        } ->
          planned =
            Map.put_new_lazy(planned, ref, fn ->
              {value, gradients} = original

              results =
                case plan_of.(ref) do
                  false -> original
                  opts -> planned(value, gradients, opts, early?)
                end

              Composite.flatten_list([results])
            end)

          # The plan is made of the gradient as it was traced, and gradients
          # taken inside it are planned in what comes out.
          {result, acc} = replan(Enum.at(planned[ref], place), {done, planned}, how)

          {if(again?,
             do: put_in(node.data.args, [result, node.data.args |> tl() |> hd()]),
             else: result
           ), acc}

        _ ->
          {args, acc} = Tree.apply_args(node, :all, {done, planned}, &replan(&1, &2, how))
          {put_in(node.data.args, args), acc}
      end

    {node, {Map.put(done, id, node), planned}}
  end

  # A block is one operation to the plan, which keeps its result whole. It
  # is replaced by its body before the gradient is taken, so that the plan
  # chooses among the operations inside, unless the compiler may run it
  # with an implementation of its own. A compiler says which blocks those
  # are. One that does not say is taken to have its own for every block
  # but those made only of element-wise operations and reductions, such as
  # an activation.
  defp open_blocks(expr) do
    {expr, _opened} = Composite.traverse(expr, %{}, &open_block/2)
    expr
  end

  defp open_block(%T{data: %Expr{id: id, op: op}} = node, opened) do
    case opened do
      %{^id => node} ->
        {node, opened}

      %{} ->
        {args, opened} =
          Tree.apply_args(node, :scope, opened, fn
            %T{data: %Expr{}} = arg, opened -> open_block(arg, opened)
            arg, opened -> {arg, opened}
          end)

        node = put_in(node.data.args, args)

        {node, opened} =
          if op == :block, do: block_body(node, opened), else: {node, opened}

        {node, Map.put(opened, id, node)}
    end
  end

  defp open_block(other, opened), do: {other, opened}

  defp block_body(%T{data: %Expr{args: [struct, in_args, _expr, callback]}} = block, opened) do
    body = Kernel.apply(callback, [struct | in_args])

    operands =
      for %T{data: %Expr{id: id}} <-
            in_args |> Enum.reject(&is_list/1) |> Composite.flatten_list(),
          into: %{},
          do: {id, true}

    # Whether the compiler has its own implementation of the block, or
    # nil when it does not say.
    own? = Nx.Defn.Compiler.block?(struct)

    with %T{vectorized_axes: []} <- body,
         false <- own? == true,
         true <-
           own? == false or
             body |> collect(%{}, operands) |> Map.values() |> Enum.all?(&opens?/1) do
      # The body may have blocks of its own.
      open_block(body, opened)
    else
      _ -> {block, opened}
    end
  end

  defp opens?(%T{data: %Expr{op: op}}),
    do: op in @unary or op in @binary or op in @reductions or op in @views or op in @inputs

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
  kept, whatever its operation and the price. The results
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
    * `:held_at_peak` - what the estimate counts at the step it is highest,
      each as `{result, first step, last step, bytes}`. A kept result has
      `-1` as its first step, and a result of the gradient nothing reads
      has `:infinity` as its last
    * `:held` - everything the estimate counts at any step, in the same form

  The operations that depend on the incoming gradient are the ones computed
  from the seed `value_and_grad/3` marks. Without a marked seed, they are
  all the operations that `value` is not computed from.

  ## Options

  Without a `:recompute_price`, only the operations the compiler merges with
  the ones around them are computed again.

    * `:compiler` - a compiler module. The plan asks its
      `c:Nx.Defn.Compiler.__merges__/1` which operations it merges into
      their readers, which may be computed again and take no memory in the
      estimate. For an operation the compiler does not answer for, or
      without a compiler, those are the element-wise operations and the
      reductions. `value_and_grad/3` passes the compiler the function is
      traced for.

    * `:recompute_price` - a number. Any operation without a scope or a
      side effect may then be computed again, and doing so costs this price
      times the work of the operation in bytes moved, where keeping its
      result costs its size. `0` keeps only the inputs, and a large price
      keeps everything the gradient reads.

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
      `conv` and makes one copy per reader of everything else. `:held`
      shares the copies of the operations the compiler does not merge
      into their readers, as `c:Nx.Defn.Compiler.__merges__/1` says, and
      makes one copy per reader of the rest: a compiler holds the first
      kind whoever reads them, and a shared copy of the second kind is a
      result in memory it would not have had. Defaults to `:shared`, and
      to `:auto` with a `:memory_budget`, whose estimate takes an
      element-wise result computed again to be held by no one. Which of
      `:shared` and `:held` takes less differs by model: `:held` took
      less on convolutions and on encoders on the host, and a third more
      on a scan written as many small steps.

    * `:memory_budget` - a number of bytes. After the cut, kept results
      are dropped one at a time until `:estimated_peak` fits, or until no
      single drop lowers it. Results marked with `keep/1` and those of
      operations with a scope or a side effect are never dropped. The
      estimate counts the kept results and the results of operations such
      as `dot` that are computed again, each for as long as the gradient
      needs it, taking the gradient to read the function from its last
      operation to its first. Of the gradient's own results it counts
      the `dot`s, the `conv`s and what they read.

  `value_and_grad/3` also takes two options that mark results as ones to
  compute early, with `early: true` metadata. A compiler that orders a
  program itself may otherwise leave them for last and hold what they
  read until then.

    * `:mark_value` - marks the value of the function.
    * `:mark_gradients` - marks the `dot`s of the gradient with a result
      smaller than what they read, such as the gradient of the weights of
      a layer. They are also rewritten before the other readers of what
      they read, so that a copy they share with a later reader is made
      for them.

  Both default to `:auto`, which marks when `Nx.Defn.Compiler.early?/0`
  says the compiler acts on marks. With a compiler that orders a program
  itself and does not act on them, `mark_gradients: true` takes more
  memory than `false`.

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
      estimated_peak: plan.estimated_peak,
      held_at_peak: plan.held_at_peak,
      held: plan.held
    }
  end

  @doc """
  Lists options for `value_and_grad/3` worth measuring, each with the
  estimate of its plan, from the lowest estimate to the highest.

  The estimate of `:memory_budget` does not see what a compiler merges nor
  the order it runs operations in, and which copies and which marks take
  the least memory differs from one function and one compiler to the
  next. This lists the plans the budget goes through on its way down,
  with each choice of copies and of marks. `search/3` compiles them and
  keeps the best.

  `value` and `gradients` are as in `plan/3`. `opts` are options of `plan/3`
  that every candidate starts from.
  """
  def candidates(value, gradients, opts \\ []),
    do: value |> levels(gradients, opts) |> Enum.concat()

  # The candidates in groups of one estimate, lowest first: the estimates
  # a budget of zero goes through, each at least a twentieth under the one
  # before it, and the last of them whatever it is under. A budget equal
  # to one of them stops there.
  #
  # Each carries the drops that budget went through, as `:replay`, so that
  # planning it does not find them again.
  defp levels(value, gradients, opts),
    do: levels(cut(value, gradients, opts ++ [memory_budget: 0]), opts)

  defp levels(%{budget_stops: [first | rest], budget_drops: drops}, opts) do
    lowest = List.last([first | rest])

    stops =
      case Enum.reduce(rest, [first], fn stop, [last | _] = stops ->
             if stop <= last * 0.95, do: [stop | stops], else: stops
           end) do
        [^lowest | _] = stops -> stops
        stops -> [lowest | stops]
      end

    for stop <- stops do
      for copies <- [:auto, :shared],
          marks <- @marks,
          do: {opts ++ [memory_budget: stop, copies: copies, replay: drops] ++ marks, stop}
    end
  end

  @doc """
  Finds the options for `value_and_grad/3` that take the least memory, or
  the fastest that fit a budget, by measuring.

  It lists the candidates of `candidates/3` for `value` and `gradients`,
  which are as in `plan/3` and come from `trace/2`, and calls `:measure`
  with the options of some of them. `:measure` returns the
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

    * `:measure` - required, as above
    * `:time` - a function that is given the options of a candidate and
      returns the time its gradient takes, in any unit, which means
      running it. It is called only for the candidates the memory leaves
      to choose from: those that fit the budget, or those within
      `:memory_slack` of the least memory.
    * `:memory_budget` - a number of bytes. The candidates are then
      measured from the highest estimate that fits, which computes the
      least again, towards the lowest, until one is measured to fit. Of
      those measured to fit, the fastest is kept. Without a budget, or
      when none fits, one candidate of each estimate is measured from
      the lowest, until two in a row take more than the least so far, and
      the one that takes the least memory is kept, or with `:time` the
      fastest of those within `:memory_slack` of it.
    * `:memory_slack` - a fraction of the least memory measured. Defaults
      to `0.05`.
    * `:max_measured` - the most candidates to measure without a budget,
      and of one start with one. Defaults to `8`.
    * `:max_growth` - a candidate is not measured when its gradient has
      more than this many times the operations of the gradient it is
      planned from. Defaults to `8`. Without a budget no candidate of a
      start is measured once its drops take it past this, and the plan of
      the start as it is still is. A plan that drops every state of a
      loop written out step by step computes each state again from the one
      before it, for every operation that reads it, and has been 10 to 24
      times the size. The largest candidate that took the least memory of
      its search was 3.8 times the size.
    * `:starts` - a list of options of `plan/3` that shape the cut, each of
      which the candidates are listed for. Defaults to no option, a
      `:recompute_price` of `0.003`, and that price with
      `:whole_recomputations`, or to no option alone when `opts` has one of
      the two. Starts that keep the same results are measured once. Without
      a budget one candidate of each start is measured and the start that
      takes the least is followed. With a budget every start is measured
      down to a candidate that fits, the starts after the first with half
      of `:max_measured`.

  Any other option is one of `plan/3` that every candidate starts from.

  Without `:time`, the fastest of the candidates that fit a budget is taken
  to be the one that computes the least again, by the count of `plan/3`,
  then the one that takes the least memory. The candidates with other
  copies or without marks are measured only with `:time`.

  Returns a map with the `:options` to pass to `value_and_grad/3`, the
  `:memory` and the `:time` measured for them, and `:measured`, a list of
  `{options, estimate, memory, time}` for every candidate measured. The
  time is `nil` for a candidate that was not timed.
  """
  def search(value, gradients, opts) do
    {measure, opts} = Keyword.pop!(opts, :measure)
    {time, opts} = Keyword.pop(opts, :time)
    {budget, opts} = Keyword.pop(opts, :memory_budget)
    {slack, opts} = Keyword.pop(opts, :memory_slack, 0.05)
    {max_measured, opts} = Keyword.pop(opts, :max_measured, 8)
    {max_growth, opts} = Keyword.pop(opts, :max_growth, 8)

    {starts, opts} =
      Keyword.pop_lazy(opts, :starts, fn ->
        if Keyword.has_key?(opts, :recompute_price) or
             Keyword.has_key?(opts, :whole_recomputations),
           do: [[]],
           else: @starts
      end)

    measure = fn {options, estimate} -> {options, estimate, measure.(options)} end

    # A plan that computes again a result read by many operations, each
    # from another result it computes again, can be many times the size of
    # the gradient it starts from. Such a program is slow to compile and
    # has taken more memory than the plain one wherever it was measured.
    operations = map_size(Composite.reduce({value, gradients}, %{}, &collect(&1, &2, %{})))

    too_large? = fn options ->
      rewritten = recompute(value, gradients, options)
      size = map_size(Composite.reduce({value, rewritten}, %{}, &collect(&1, &2, %{})))
      size > max_growth * operations
    end

    # The plan of a start at a budget of zero. Without a budget of the
    # caller the drops are made a number at a time, twice as many each
    # time, and the start is given up once its program is too large:
    # finding every drop of a large gradient takes minutes, and a higher
    # estimate of such a start took more memory than the start as it is.
    lowest = fn
      _lowest, start, _drops, _limit when budget != nil ->
        cut(value, gradients, opts ++ start ++ [memory_budget: 0])

      lowest, start, drops, limit ->
        options = opts ++ start ++ [memory_budget: 0, replay: drops, max_drops: limit]
        cut = cut(value, gradients, options)

        cond do
          too_large?.(options) -> nil
          length(cut.budget_drops) < limit -> cut
          true -> lowest.(lowest, start, cut.budget_drops, limit * 2)
        end
    end

    # The candidates of each start, and one start of those that keep the
    # same results with and without a budget. Under a budget the lowest
    # estimates of a start are passed over while their program is too
    # large.
    all_levels =
      starts
      |> Enum.map(fn start ->
        {start, cut(value, gradients, opts ++ start), lowest.(lowest, start, [], 16)}
      end)
      |> Enum.reject(fn {_start, _as_it_is, lowest} -> lowest == nil end)
      |> Enum.uniq_by(fn {_start, as_it_is, lowest} ->
        {Enum.sort(Map.keys(as_it_is.keep)), Enum.sort(Map.keys(lowest.keep))}
      end)
      |> Enum.map(fn {start, _as_it_is, lowest} ->
        levels = levels(lowest, opts ++ start)

        if budget,
          do: Enum.drop_while(levels, fn [{options, _} | _] -> too_large?.(options) end),
          else: levels
      end)
      |> Enum.reject(&(&1 == []))

    # The plans of each start estimated to fit, from the one that computes
    # the least again.
    estimated_to_fit =
      for levels <- all_levels do
        levels
        |> Enum.reverse()
        |> Enum.drop_while(fn [{_options, estimate} | _] -> !budget or estimate > budget end)
      end

    measured =
      cond do
        all_levels == [] ->
          []

        Enum.all?(estimated_to_fit, &(&1 == [])) ->
          # Without a budget, the first candidate of the lowest estimate of
          # each start, and then of each further estimate of the start that
          # took the least, until two in a row take more than the least so
          # far: the lowest estimate is not always the least measured, but
          # what is measured follows the estimate from there on.
          lowest = for [[first | _] | _] <- all_levels, do: measure.(first)
          least = Enum.min_by(lowest, &elem(&1, 2))
          [_lowest | rest] = Enum.at(all_levels, Enum.find_index(lowest, &(&1 == least)))

          {further, _least, _misses} =
            rest
            |> Enum.take(max_measured - length(lowest))
            |> Enum.reduce_while({[], elem(least, 2), 0}, fn [first | _],
                                                             {further, least, misses} ->
              {_options, _estimate, memory} = measured = measure.(first)
              misses = if memory < least, do: 0, else: misses + 1
              acc = {[measured | further], min(memory, least), misses}
              if misses == 2, do: {:halt, acc}, else: {:cont, acc}
            end)

          # The lowest estimate of that start is where no drop lowers the
          # estimate, which covers the gradient only. One and then two drops
          # past it are measured too, for as long as they take less.
          [[{bottom, _estimate} | _] | _] =
            Enum.at(all_levels, Enum.find_index(lowest, &(&1 == least)))

          kept = &(cut(value, gradients, &1).keep |> Map.keys() |> Enum.sort())
          so_far = (lowest ++ further) |> Enum.map(&elem(&1, 2)) |> Enum.min()

          {beyond, _so_far, _kept} =
            Enum.reduce_while(1..2, {[], so_far, kept.(bottom)}, fn past,
                                                                    {beyond, so_far, before} ->
              options = Keyword.merge(bottom, memory_budget: 0, past: past)

              kept = kept.(options)

              if kept == before or too_large?.(options) do
                {:halt, {beyond, so_far, before}}
              else
                estimate = plan(value, gradients, options).estimated_peak
                {_options, _estimate, memory} = measured = measure.({options, estimate})
                acc = {[measured | beyond], min(memory, so_far), kept}
                if memory < so_far, do: {:cont, acc}, else: {:halt, acc}
              end
            end)

          # With a time to choose by, the other candidates of the estimate
          # that took the least: one without marks can be faster.
          others =
            if time do
              {_options, estimate, _memory} = Enum.min_by(lowest ++ further, &elem(&1, 2))

              [_first | others] =
                Enum.find(
                  [hd(Enum.at(all_levels, Enum.find_index(lowest, &(&1 == least)))) | rest],
                  fn
                    [{_options, level} | _] -> level == estimate
                  end
                )

              Enum.map(others, measure)
            else
              []
            end

          lowest ++ further ++ beyond ++ others

        true ->
          # The first start is measured as if it were alone, and each other
          # one with half as many measurements.
          estimated_to_fit
          |> Enum.with_index()
          |> Enum.flat_map(fn {levels, index} ->
            left = if index == 0, do: max_measured, else: div(max_measured, 2)
            measure_down(levels, left, budget, measure, time != nil)
          end)
      end

    # Without a budget, or when every candidate was passed over, the plan
    # of each start with none of the options chosen here is a candidate
    # too. The others are listed with a budget
    # of their own, which makes copies another way, and none of them has to
    # take less than it. On a scan written as many small steps the plan of
    # a start with a price took the least memory and the least time, and
    # no candidate with a budget came near it.
    measured =
      if budget && measured != [] do
        measured
      else
        as_they_are =
          for start <- Enum.uniq([[] | starts]),
              options = opts ++ start,
              not Enum.any?(measured, &(elem(&1, 0) == options)),
              do: measure.({options, plan(value, gradients, options).estimated_peak})

        measured ++ as_they_are
      end

    least = measured |> Enum.map(&elem(&1, 2)) |> Enum.min()

    # Without a time there is nothing to give memory up for, but under a
    # budget.
    fits =
      cond do
        budget && least <= budget -> budget
        time -> least * (1 + slack)
        true -> least
      end

    measured =
      for {options, estimate, memory} <- measured,
          do: {options, estimate, memory, if(time && memory <= fits, do: time.(options))}

    {options, _estimate, memory, time} =
      measured
      |> Enum.filter(&(elem(&1, 2) <= fits))
      |> Enum.min_by(fn
        {options, _estimate, memory, nil} ->
          {plan(value, gradients, options).again_work, memory}

        {_options, _estimate, memory, time} ->
          {time, memory}
      end)

    # The drops are of this trace of the gradient and are left out of what
    # is returned.
    measured =
      for {options, estimate, memory, time} <- measured,
          do: {Keyword.delete(options, :replay), estimate, memory, time}

    %{options: Keyword.delete(options, :replay), memory: memory, time: time, measured: measured}
  end

  # Measures one group of candidates after another, from the highest
  # estimate, until one fits the budget. The first of a group is measured
  # first, the one with the default copies and marks: it takes the least
  # memory of its group on every function measured so far. When it fits,
  # the rest of the group is measured if there is a time to choose by.
  # When it does not, it says how many bytes the estimate is under what is
  # measured, which changes little from one group to the next, and the
  # groups that would not fit by that much are passed over.
  defp measure_down([[first | others] | rest], left, budget, measure, others?) when left > 0 do
    {_options, estimate, memory} = measured = measure.(first)

    cond do
      memory <= budget and others? ->
        [measured | others |> Enum.take(left - 1) |> Enum.map(measure)]

      memory <= budget ->
        [measured]

      true ->
        reach = budget - (memory - estimate)

        rest =
          case Enum.drop_while(rest, fn [{_options, next} | _] -> next > reach end) do
            [] -> Enum.take(rest, -1)
            rest -> rest
          end

        [measured | measure_down(rest, left - 1, budget, measure, others?)]
    end
  end

  defp measure_down(_levels, _left, _budget, _measure, _others?), do: []

  defp computed_again(%T{data: %Expr{id: id}} = node, keep, again) do
    if is_map_key(again, id) or is_map_key(keep, id) or input?(node),
      do: again,
      else:
        Enum.reduce(operand_nodes(node), Map.put(again, id, node), &computed_again(&1, keep, &2))
  end

  defp cut(value, gradients, opts) do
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

    whole? = Keyword.get(opts, :whole_recomputations, false)
    compiler = opts[:compiler]
    merges = &merges(compiler, &1)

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

    # A result computed in one clause of a `cond` is computed again in the
    # clause of the gradient that reads it. Kept, a compiler has to compute
    # it before both, with the other clauses of its `cond`, whichever of
    # them is taken.
    outside = Tree.scope_ids(value)

    tags =
      for {id, node} <- needed,
          is_map_key(forward, id) and not is_map_key(outside, id),
          not input?(node) and node.data.op not in @scoped and node.data.op != :constant,
          not is_map_key(tags, id),
          into: tags,
          do: {id, :recompute}

    edges =
      Enum.flat_map(needed, fn {id, %T{data: %Expr{op: op}} = node} ->
        input? = input?(node)
        merged? = merges.(op) != :none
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

            merged? and op not in @views and whole? and not reads_unmerged?(node) ->
              :infinity

            true ->
              bytes(node)
          end

        from_source =
          cond do
            input? or op in @scoped or tag == :keep ->
              [{:source, {:in, id}, :infinity}]

            tag == :recompute or is_map_key(marks, id) ->
              []

            # With a price, computing a result of the function again costs
            # the price times the work of the operation, in place of the
            # list of operations that may run again.
            is_number(opts[:recompute_price]) ->
              price =
                if is_map_key(forward, id),
                  do: round(opts[:recompute_price] * work(node)),
                  else: 0

              if price > 0, do: [{:source, {:in, id}, price}], else: []

            merged? or op in [:elem, :metadata] ->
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

    # A compiler stops merging an operation into its readers once that
    # would repeat it too many times. Its result is then in memory, as
    # that of a reduction is.
    over = over_limit(Map.merge(needed, tangent), merges, merge_limit(compiler, opts))

    merges = fn %T{data: %Expr{id: id, op: op}} ->
      if is_map_key(over, id), do: :operands, else: merges.(op)
    end

    steps = Enum.reduce(Map.values(tangent), %{}, &latest(&1, tangent_users, steps, merges, &2))
    {readers, read_points} = reader_steps(tangent, steps, tangent_users, merges)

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
          merges.(node) == :result -> {id, :merged}
          # Over the limit, it is in memory when it is computed again, once
          # for each reader: `:copies` makes a copy per reader of anything
          # but a `dot` or a `conv`.
          is_map_key(over, id) -> {id, {:each, bytes(node)}}
          true -> {id, bytes(node)}
        end
      end)

    # A kept slice of an input, such as the weights of one layer, is made
    # when it is first read and not before the gradient starts.
    on_demand = for {id, node} <- needed, view_of_input?(node), into: %{}, do: {id, true}

    # The function runs before the gradient, from the shallowest operation
    # to the deepest, at the steps before -1. A result a compiler does not
    # merge is in memory from its own step to that of its last reader.
    depths = Enum.reduce(Map.values(forward), depths, &depth/2)
    deepest = forward |> Map.keys() |> Enum.map(&Map.fetch!(depths, &1)) |> Enum.max(fn -> 0 end)

    forward_users =
      for {_id, user} <- forward, operand <- operand_nodes(user), reduce: %{} do
        users -> Map.update(users, operand.data.id, [user], &[user | &1])
      end

    last =
      Enum.reduce(Map.values(forward), %{}, &last_read(&1, forward_users, depths, merges, &2))

    function =
      for {id, node} <- forward,
          not input?(node) and node.data.op not in @scoped,
          node.data.op not in [:metadata, :elem] and merges.(node) != :result,
          is_map_key(forward_users, id),
          into: %{} do
        {id,
         {Map.fetch!(depths, id) - deepest - 2, Map.fetch!(last, id) - deepest - 2, bytes(node)}}
      end

    starts = Map.new(forward, fn {id, _node} -> {id, Map.fetch!(depths, id) - deepest - 2} end)

    estimate = %{
      function: function,
      starts: starts,
      order: order,
      counted: counted,
      on_demand: on_demand,
      depths: depths,
      steps: Map.take(readers, Map.keys(read)),
      points: if(map_size(over) > 0, do: Map.take(read_points, Map.keys(read))),
      gradient: gradient_held(tangent, steps, readers, tangent_users, merges)
    }

    {keep, stops} =
      case opts[:memory_budget] do
        nil ->
          {keep, [{estimated_peak(keep, estimate), nil}]}

        budget ->
          fixed = for {id, :keep} <- tags, into: %{}, do: {id, true}
          drops = Keyword.get(opts, :drops, :at_peak)
          past = Keyword.get(opts, :past, 0)
          peak = estimated_peak(keep, estimate)

          # The drops a lower budget went through for this gradient are
          # followed down to this one in place of being found again.
          {keep, peak, stops} =
            replay(keep, peak, [{peak, nil}], budget, Keyword.get(opts, :replay, []))

          limit = Keyword.get(opts, :max_drops, :infinity)
          within_budget(keep, peak, stops, budget, fixed, estimate, drops, past, limit)
      end

    %{
      read: read,
      keep: keep,
      tangent: tangent,
      forward: forward,
      backward: backward,
      estimated_peak: estimated_peak(keep, estimate),
      held_at_peak:
        for {low, high, bytes, id} <- keep |> peak(estimate) |> elem(2) do
          {Map.get(needed, id) || Map.get(tangent, id) || Map.fetch!(forward, id), low, high,
           bytes}
        end,
      held:
        for {low, high, bytes, id} <- List.wrap(with(:scoped <- held(keep, estimate), do: [])) do
          {Map.get(needed, id) || Map.get(tangent, id) || Map.fetch!(forward, id), low, high,
           bytes}
        end,
      budget_stops: stops |> Enum.reverse() |> Enum.map(&elem(&1, 0)),
      budget_drops: for({peak, id} <- Enum.reverse(stops), id != nil, do: {id, peak})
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

  # The depth of the last operation of the function that reads each result
  # from memory: a reader a compiler merges reads it when its own readers
  # run.
  defp last_read(%T{data: %Expr{id: id}}, users, depths, merges, last) do
    if is_map_key(last, id) do
      last
    else
      through? = &(merges.(&1) == :result or &1.data.op in [:metadata, :elem])
      readers = Map.get(users, id, [])

      last =
        Enum.reduce(readers, last, fn reader, last ->
          if through?.(reader), do: last_read(reader, users, depths, merges, last), else: last
        end)

      at =
        readers
        |> Enum.map(&Map.fetch!(if(through?.(&1), do: last, else: depths), &1.data.id))
        |> Enum.max(fn -> Map.fetch!(depths, id) end)

      Map.put(last, id, at)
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
  defp latest(%T{data: %Expr{id: id}} = node, users, steps, merges, latest) do
    if is_map_key(latest, id) do
      latest
    else
      case if(merges.(node) == :result, do: Map.get(users, id, []), else: []) do
        [] ->
          Map.put(latest, id, Map.fetch!(steps, id))

        readers ->
          latest = Enum.reduce(readers, latest, &latest(&1, users, steps, merges, &2))
          first = readers |> Enum.map(&Map.fetch!(latest, &1.data.id)) |> Enum.min()
          Map.put(latest, id, first - 1)
      end
    end
  end

  # The first and the last step that read each operand of the gradient. An
  # operation a compiler merges into its readers reads its operands when
  # they run, so the gradient of an activation holds the result of the layer
  # and the incoming gradient until the operation that takes its result.
  defp reader_steps(tangent, steps, users, merges) do
    runs = Enum.reduce(Map.values(tangent), %{}, &runs(&1, steps, users, merges, &2))

    readers =
      for {id, node} <- tangent, operand <- operand_nodes(node), reduce: %{} do
        readers ->
          {low, high} = Map.fetch!(runs, id)

          Map.update(readers, operand.data.id, {low, high}, fn {first, last} ->
            {min(first, low), max(last, high)}
          end)
      end

    # The steps themselves, for a result that is made again for each reader.
    points =
      for {id, node} <- tangent, operand <- operand_nodes(node), reduce: %{} do
        points ->
          {low, high} = Map.fetch!(runs, id)
          Map.update(points, operand.data.id, Enum.uniq([low, high]), &[low, high | &1])
      end

    {readers, Map.new(points, fn {id, steps} -> {id, Enum.sort(Enum.uniq(steps))} end)}
  end

  # The first and the last step an operation of the gradient runs at: its
  # own when it has a result in memory, those of its readers otherwise.
  defp runs(%T{data: %Expr{id: id}} = node, steps, users, merges, runs) do
    if is_map_key(runs, id) do
      runs
    else
      readers = Map.get(users, id, [])

      if readers == [] or in_memory?(node, users, merges) do
        step = Map.fetch!(steps, id)
        Map.put(runs, id, {step, step})
      else
        runs = Enum.reduce(readers, runs, &runs(&1, steps, users, merges, &2))
        spans = Enum.map(readers, &Map.fetch!(runs, &1.data.id))
        low = spans |> Enum.map(&elem(&1, 0)) |> Enum.min()
        high = spans |> Enum.map(&elem(&1, 1)) |> Enum.max()
        Map.put(runs, id, {low, high})
      end
    end
  end

  # Whether an operation of the gradient has its result in memory: one the
  # compiler does not merge into its readers, or one it does that an
  # operation such as a `dot` reads, which needs its operands in memory.
  defp in_memory?(%T{data: %Expr{op: op}} = node, users, merges) do
    merges.(node) != :result or (op not in @views and read_by_unmerged?(node, users, merges))
  end

  # The operations a compiler merges into their readers that it would have
  # to repeat more than `limit` times to do so, by id.
  #
  # A reader with the shape of what it reads, or a `transpose`, reads it at
  # the place it is itself computed for, so however many of those read a
  # result, it is computed once for each place. Any other reader, such as a
  # `slice` or a `pad`, reads it at a place of its own, once for each time
  # it is itself repeated. A scan that reads each stage at two offsets
  # doubles the count with every stage.
  defp over_limit(_nodes, _merges, :infinity), do: %{}

  defp over_limit(nodes, merges, limit) do
    users =
      for {_id, user} <- nodes,
          operand <- Enum.uniq_by(operand_nodes(user), & &1.data.id),
          is_map_key(nodes, operand.data.id),
          reduce: %{} do
        users -> Map.update(users, operand.data.id, [user], &[user | &1])
      end

    repeats = Enum.reduce(Map.values(nodes), %{}, &repeats(&1, users, merges, limit, &2))
    for {id, {_count, _places, true}} <- repeats, into: %{}, do: {id, true}
  end

  # For each operation: how many times it is repeated, the operations whose
  # places it is computed for with the count of each, and whether it is
  # over the limit.
  defp repeats(%T{data: %Expr{id: id, op: op}} = node, users, merges, limit, repeats) do
    if is_map_key(repeats, id) do
      repeats
    else
      readers = Map.get(users, id, [])
      repeats = Enum.reduce(readers, repeats, &repeats(&1, users, merges, limit, &2))

      entry =
        if readers == [] or merges.(op) != :result do
          {1, %{id => 1}, false}
        else
          {places, own} =
            Enum.reduce(readers, {%{}, 0}, fn reader, {places, own} ->
              {count, reader_places, _over?} = Map.fetch!(repeats, reader.data.id)

              if reader.data.op == :transpose or reader.shape == node.shape,
                do: {Map.merge(places, reader_places), own},
                else: {places, own + count}
            end)

          places = if own > 0, do: Map.put(places, id, own), else: places
          count = places |> Map.values() |> Enum.sum()

          # A broadcast is merged whatever it costs: the other choice is
          # to hold what it repeats.
          if count > limit and op not in [:broadcast, :metadata, :elem],
            do: {1, %{id => 1}, true},
            else: {count, places, false}
        end

      Map.put(repeats, id, entry)
    end
  end

  # The `dot`s and `conv`s of the gradient, each held from its step to that
  # of its last reader. One nothing reads is a result of the gradient and
  # is held to the end. The other operations of the gradient are left out:
  # counting the padding that places the gradient of one layer among the
  # weights of all of them made the end of the gradient the peak on the
  # host, where a compiler merges it.
  #
  # An element-wise result that a `dot` or a `conv` of the gradient reads is
  # counted too, such as the incoming gradient of a layer: an operand of
  # those has to be in memory, whatever a compiler merges. Left out, the
  # estimate was one such result under what XLA reports on every model
  # measured.
  defp gradient_held(tangent, steps, readers, users, merges) do
    for {id, node} <- tangent,
        not input?(node) and node.data.op not in @scoped,
        in_memory?(node, users, merges),
        node.data.op in [:dot, :conv] or is_map_key(users, id) do
      last =
        case readers do
          %{^id => {_first, last}} -> last
          %{} -> :infinity
        end

      {Map.fetch!(steps, id), last, bytes(node), id}
    end
  end

  # Whether a `dot` or a `conv` of the gradient reads `node`, directly or
  # through operations that only rearrange it.
  defp read_by_unmerged?(%T{data: %Expr{id: id}}, users, merges) do
    users
    |> Map.get(id, [])
    |> Enum.any?(fn %T{data: %Expr{op: op}} = user ->
      merges.(user) == :none or (op in @views and read_by_unmerged?(user, users, merges))
    end)
  end

  # Drops kept results, one at a time, until the estimate fits the budget
  # or no single drop lowers it. It looks only at the kept results held at
  # the step the estimate peaks at, since no other drop can lower it, and
  # drops the largest that lowers the estimate. Ties go to the cheapest to
  # compute again, then to the one nearest the inputs.
  #
  # With `drops: :best` it tries every kept result each time and drops the
  # one that lowers the estimate most. That is one estimate per kept result
  # per drop, which did not finish in fifteen minutes on an unrolled
  # recurrent network with 649 kept results, and it found the same plans on
  # all but one of fifteen models.
  #
  # Returns the kept results and the estimates the search went through,
  # from the last to the first.
  #
  # It stops after `limit` drops, those of `:replay` included.
  #
  # With `past`, that many more drops are made when none lowers the
  # estimate, each the one of the kept results held at the peak that raises
  # it least. The estimate covers the gradient only, and a drop it sees no
  # gain in can still lower what the function holds before the gradient.
  defp replay(keep, peak, stops, budget, [{id, new_peak} | rest])
       when peak > budget and is_map_key(keep, id),
       do: replay(Map.delete(keep, id), new_peak, [{new_peak, id} | stops], budget, rest)

  defp replay(keep, peak, stops, _budget, _drops), do: {keep, peak, stops}

  defp within_budget(keep, peak, stops, budget, _fixed, _estimate, _drops, _past, limit)
       when peak <= budget or length(stops) > limit,
       do: {keep, stops}

  defp within_budget(keep, peak, stops, budget, fixed, estimate, drops, past, limit) do
    droppable? = fn id ->
      not is_map_key(fixed, id) and Map.fetch!(keep, id).data.op not in @scoped
    end

    next =
      case drops do
        :best ->
          for {id, node} <- keep,
              droppable?.(id),
              new_peak = estimated_peak(Map.delete(keep, id), estimate),
              new_peak < peak do
            {new_peak, work(node), Map.fetch!(estimate.depths, id), id}
          end
          |> Enum.min(fn -> nil end)

        :at_peak ->
          {_peak, _at, held} = peak(keep, estimate)

          for({_low, _high, bytes, id} <- held, is_map_key(keep, id), droppable?.(id)) do
            {-bytes, work(Map.fetch!(keep, id)), Map.fetch!(estimate.depths, id), id}
          end
          |> Enum.sort()
          |> Enum.find_value(fn {_bytes, work, depth, id} ->
            new_peak = estimated_peak(Map.delete(keep, id), estimate)
            if new_peak < peak, do: {new_peak, work, depth, id}
          end)
      end

    next =
      if next == nil and past > 0 do
        {_peak, at, held} = peak(keep, estimate)

        # A drop whose result is computed again at the step of the peak
        # leaves as much held there, and gains nothing if the estimate is
        # right about that step. The drops that lower it come first.
        for({_low, _high, _bytes, id} <- held, is_map_key(keep, id), droppable?.(id)) do
          case held(Map.delete(keep, id), estimate) do
            :scoped ->
              nil

            held ->
              here =
                for {low, high, bytes, _id} <- held, low <= at and at <= high, reduce: 0 do
                  sum -> sum + bytes
                end

              {new_peak, _at, _held} = most_at_once(held)
              relieves = if here < peak, do: 0, else: 1

              {relieves, new_peak, work(Map.fetch!(keep, id)), Map.fetch!(estimate.depths, id),
               id}
          end
        end
        |> Enum.reject(&is_nil/1)
        |> Enum.min(fn -> nil end)
        |> case do
          nil -> nil
          {_relieves, new_peak, work, depth, id} -> {new_peak, work, depth, id}
        end
      else
        next
      end

    case next do
      {new_peak, _work, _depth, id} ->
        keep = Map.delete(keep, id)
        past = if new_peak < peak, do: past, else: past - 1
        stops = [{new_peak, id} | stops]
        within_budget(keep, new_peak, stops, budget, fixed, estimate, drops, past, limit)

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
  defp estimated_peak(keep, estimate), do: keep |> peak(estimate) |> elem(0)

  # The estimate with the first step that takes that much and what is held
  # at that step, each as `{first step, last step, bytes, id}`.
  defp peak(keep, estimate) do
    case held(keep, estimate) do
      :scoped -> {:infinity, nil, []}
      held -> most_at_once(held)
    end
  end

  # Everything the estimate counts, each as `{first step, last step, bytes,
  # id}`, or `:scoped` when `keep` would have an operation with a scope or a
  # side effect run again.
  defp held(keep, estimate) do
    %{order: order, counted: counted, steps: steps, gradient: gradient} = estimate
    on_demand = estimate.on_demand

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

    # The steps each result made again for each reader is read at. A result
    # computed once and shared is read where it is first needed, and one
    # merged into its readers where they are.
    points =
      if estimate.points do
        Enum.reduce(order, estimate.points, fn {id, operands}, points ->
          case spans do
            %{^id => {low, _high}} when not is_map_key(keep, id) ->
              mine =
                case Map.fetch!(counted, id) do
                  count when is_integer(count) -> [low]
                  _merged_or_each -> Map.get(points, id, [low])
                end

              Enum.reduce(operands, points, fn operand, points ->
                Map.update(points, operand, mine, &:lists.umerge(&1, mine))
              end)

            %{} ->
              points
          end
        end)
      end

    # A merged result computed again takes nothing and is left out.
    held =
      Enum.flat_map(spans, fn {id, {low, high}} ->
        count = Map.fetch!(counted, id)

        cond do
          count == :input ->
            []

          is_map_key(keep, id) and is_map_key(on_demand, id) ->
            [{low, high, bytes(Map.fetch!(keep, id)), id}]

          # Held from the step of the function that computes it.
          is_map_key(keep, id) ->
            [{Map.get(estimate.starts, id, -1), high, bytes(Map.fetch!(keep, id)), id}]

          count == :merged ->
            []

          count == :scoped ->
            [:scoped]

          is_integer(count) ->
            [{low, high, count, id}]

          true ->
            {:each, bytes} = count
            for step <- Map.get(points, id, [low]), do: {step, step, bytes, id}
        end
      end)

    # What the function holds on its way to the kept results.
    function =
      for {id, {low, high, bytes}} <- estimate.function, not is_map_key(keep, id) do
        {low, high, bytes, id}
      end

    if :scoped in held, do: :scoped, else: function ++ held ++ gradient
  end

  # The most `held` takes at any one step, the first step it takes that
  # much at, and what is held then.
  defp most_at_once(held) do
    held = Enum.filter(held, fn {low, high, _bytes, _id} -> low <= high end)
    ends = held |> Enum.map(fn {_low, high, bytes, _id} -> {high, bytes} end) |> Enum.sort()

    {_now, _ends, {most, at}} =
      held
      |> Enum.sort()
      |> Enum.chunk_by(&elem(&1, 0))
      |> Enum.reduce({0, ends, {0, nil}}, fn [{at, _, _, _} | _] = from_here, {now, ends, most} ->
        {over, ends} = Enum.split_while(ends, fn {high, _bytes} -> high < at end)
        added = from_here |> Enum.map(&elem(&1, 2)) |> Enum.sum()
        now = now + added - (over |> Enum.map(&elem(&1, 1)) |> Enum.sum())
        {now, ends, if(now > elem(most, 0), do: {now, at}, else: most)}
      end)

    {most, at, Enum.filter(held, fn {low, high, _bytes, _id} -> low <= at and at <= high end)}
  end

  # How `compiler` merges an operation, as `c:Nx.Defn.Compiler.__merges__/1`
  # returns it. One that does not say is taken to merge the element-wise
  # operations, the reductions and the operations that only rearrange.
  defp merges(compiler, op) do
    said =
      if compiler != nil and Code.ensure_loaded?(compiler) and
           function_exported?(compiler, :__merges__, 1),
         do: compiler.__merges__(op)

    cond do
      said != nil -> said
      op in @unary or op in @binary or op in @reductions or op in @views -> :result
      true -> :none
    end
  end

  # How many times `compiler` repeats an operation to merge it into its
  # readers before it holds its result in place of that. One that does not
  # say is taken to have no limit.
  defp merge_limit(compiler, opts) do
    Keyword.get_lazy(opts, :merge_limit, fn ->
      if compiler != nil and Code.ensure_loaded?(compiler) and
           function_exported?(compiler, :__merge_limit__, 0),
         do: compiler.__merge_limit__(),
         else: :infinity
    end)
  end

  defp view_of_input?(%T{data: %Expr{op: op}} = node) when op in @views,
    do: Enum.all?(operand_nodes(node), &(input?(&1) or view_of_input?(&1)))

  defp view_of_input?(_node), do: false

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
        tangent_users: tangent_users,
        compiler: opts[:compiler],
        mark_gradients: Keyword.get(opts, :mark_gradients, false)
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
    # The planner makes nothing wait. It says which results release what
    # they read, and the compiler orders them.
    mark? = plan.mark_gradients and releases?(node, plan)

    {in_tangent, others} =
      node |> operand_nodes() |> Enum.split_with(&is_map_key(plan.tangent, &1.data.id))

    {new_in_tangent, acc} = Enum.map_reduce(in_tangent, acc, &rewrite(&1, plan, &2))

    # A `dot` that reads an operand of this operation and gives a smaller
    # result, such as the gradient of the weights of a layer, is rewritten
    # before this operation, so that the copies the two share are made for
    # the `dot`. Made for this operation, they would wait for it, and the
    # `dot` could not run before it.
    {rewritten, shared} =
      if plan.mark_gradients and not releases?(node, plan) do
        Enum.reduce(in_tangent, acc, fn operand, acc ->
          plan.tangent_users
          |> Map.get(operand.data.id, [])
          |> Enum.filter(&(&1.data.id != id and releases?(&1, plan)))
          |> Enum.filter(fn other ->
            other
            |> operand_nodes()
            |> Enum.filter(&is_map_key(plan.tangent, &1.data.id))
            |> Enum.all?(&(&1.data.id == operand.data.id))
          end)
          |> Enum.reduce(acc, fn other, acc -> other |> rewrite(plan, acc) |> elem(1) end)
        end)
      else
        acc
      end

    # With one copy per reader, an operation starts from no copies and
    # those it makes are not handed on. With :auto only the copies of
    # expensive operations are handed on, and the next reader takes them
    # through its own barrier like a kept result.
    copies = if plan.copies == :shared, do: shared, else: %{}
    held = if plan.copies in [:auto, :held], do: shared, else: %{}

    # The results of the function to compute again for this operation. It
    # reads them directly, or through operations only the gradient uses.
    {again, _seen} = Enum.reduce(others, {%{}, %{}}, &again(&1, plan, &2))
    again = Map.values(again)

    {leaves, _seen} = Enum.reduce(again, {%{}, %{}}, &leaves(&1, plan, {copies, held}, &2))
    {leaf_ids, leaves} = Enum.unzip(leaves)

    # The copies wait for the operands that depend on the seed. Those of a
    # `cond` do not: its operands are its clauses, and a condition that
    # waited for them would have every clause run before the `cond` and
    # outside it.
    {new_leaves, new_in_tangent} =
      cond do
        leaves == [] ->
          {[], new_in_tangent}

        node.data.op == :cond ->
          {barrier(leaves), new_in_tangent}

        true ->
          (leaves ++ new_in_tangent) |> barrier() |> Enum.split(length(leaves))
      end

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

        # The copies the compiler does not merge into their readers are
        # handed on: it holds their results whoever reads them.
        :held ->
          {rewritten,
           Map.merge(
             Map.filter(copies, fn {_id, data} -> merges(plan.compiler, data.op) != :result end),
             shared
           )}

        :auto ->
          {rewritten,
           Map.merge(Map.filter(copies, fn {_id, data} -> data.op in @never end), shared)}
      end

    node = replace_operands(node, Enum.zip(in_tangent ++ others, new_in_tangent ++ new_others))
    node = if mark?, do: early(node), else: node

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
  # Marks a result as one to compute as early as its operands allow. A
  # compiler that chooses the order of a program can act on it, and the
  # others compute the result as they would without the mark.
  defp early(tensor), do: Expr.metadata(tensor, %{early: true, inspect: :early})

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

  # Whether an operand of `node`, looking through views, is the result of an
  # operation a compiler does not merge into its reader, such as a `dot`.
  defp reads_unmerged?(node) do
    Enum.any?(operand_nodes(node), fn
      %T{data: %Expr{op: op}} = operand when op in @views -> reads_unmerged?(operand)
      %T{data: %Expr{op: op}} -> op in @never
    end)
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

  # Dinic's algorithm. Each round numbers the vertices by their distance
  # from the source over edges with room left, then sends flow along every
  # path that goes one distance further at each edge. One round finds many
  # paths for the price of one pass over the graph, where finding each
  # path with a pass of its own took seconds on a few thousand operations.
  defp augment(capacities, neighbours, source, sink, flow) do
    distances = distances(capacities, neighbours, [source], %{source => 0}, 1)

    case distances do
      %{^sink => _} ->
        {capacities, sent} = send_all(capacities, neighbours, distances, source, sink, 0)
        augment(capacities, neighbours, source, sink, flow + sent)

      %{} ->
        {flow, distances}
    end
  end

  defp distances(_capacities, _neighbours, [], distances, _distance), do: distances

  defp distances(capacities, neighbours, frontier, distances, distance) do
    {next, distances} =
      Enum.reduce(frontier, {[], distances}, fn from, acc ->
        Enum.reduce(Map.get(neighbours, from, []), acc, fn to, {next, distances} ->
          if not is_map_key(distances, to) and Map.fetch!(capacities, {from, to}) > 0 do
            {[to | next], Map.put(distances, to, distance)}
          else
            {next, distances}
          end
        end)
      end)

    distances(capacities, neighbours, next, distances, distance + 1)
  end

  # `edges` holds, for each vertex, the neighbours not tried yet. One that
  # leads nowhere is not tried again in this round.
  defp send_all(capacities, edges, distances, source, sink, sent) do
    case send_one(source, sink, :infinity, capacities, edges, distances) do
      {0, capacities, _edges} ->
        {capacities, sent}

      {room, capacities, edges} ->
        send_all(capacities, edges, distances, source, sink, sent + room)
    end
  end

  defp send_one(sink, sink, room, capacities, edges, _distances), do: {room, capacities, edges}

  defp send_one(from, sink, room, capacities, edges, distances) do
    case edges do
      %{^from => [to | rest]} ->
        left = Map.fetch!(capacities, {from, to})

        with true <- left > 0 and distances[to] == Map.fetch!(distances, from) + 1,
             {sent, capacities, edges} when sent > 0 <-
               send_one(to, sink, min(room, left), capacities, edges, distances) do
          capacities =
            capacities
            |> Map.update!({from, to}, &(&1 - sent))
            |> Map.update!({to, from}, &(&1 + sent))

          {sent, capacities, edges}
        else
          false ->
            send_one(from, sink, room, capacities, %{edges | from => rest}, distances)

          {0, capacities, edges} ->
            send_one(from, sink, room, capacities, %{edges | from => rest}, distances)
        end

      %{} ->
        {0, capacities, edges}
    end
  end
end
