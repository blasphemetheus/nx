defmodule EXLA.Defn.ReleaseEarly do
  @moduledoc false

  # XLA decides the order a program runs in, and it can leave an operation
  # with a small result for late while everything that operation reads
  # stays in memory. The weight gradient of a dense layer is one: a product
  # of two activations, each many times its size.
  #
  # This pass finds the operations with a result smaller than something
  # they read, and makes every other reader of that read it through a
  # barrier shared with the small result. The small result is then computed
  # first. Nothing else about the program changes.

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
  @views [:reshape, :squeeze, :transpose, :broadcast, :slice, :elem, :metadata]
  @inputs [:parameter, :constant, :tensor]

  # Operations XLA merges into the operation that reads them.
  @element_wise @unary ++ @binary ++ @reductions
  @merged @element_wise ++ @views

  @doc """
  Rewrites `expr` so that small results are computed before the other
  readers of what they are computed from.

  `kinds` is a list with `:marks`, for the results marked with `early: true`
  metadata, `:products`, for every `dot` and `conv`, and `:outputs`, which
  makes what a small output of the program does not need wait for that
  output.
  """
  def apply(expr, kinds) do
    # Experiment: with `:bodies` the body of each `while` is ordered too, as
    # a program of its own.
    expr = if :bodies in kinds, do: bodies(expr, kinds), else: expr
    nodes = Composite.reduce(expr, %{}, &collect/2)

    # The results marked as ones to compute early, with `:marks`.
    marked =
      for {_id, %T{data: %Expr{op: :metadata, args: [inner, %{early: true}]}}} <- nodes,
          :marks in kinds,
          into: %{},
          do: {inner.data.id, inner}

    if marked == %{} and kinds -- [:marks] == [],
      do: expr,
      else: tie(expr, nodes, marked, kinds)
  end

  defp bodies(expr, kinds) do
    {expr, _done} = Composite.traverse(expr, %{}, &body(&1, kinds, &2))
    expr
  end

  defp body(%T{data: %Expr{id: id}} = node, _kinds, done) when is_map_key(done, id),
    do: {%{node | data: Map.fetch!(done, id)}, done}

  defp body(%T{data: %Expr{id: id, op: op}} = node, kinds, done) do
    {args, done} =
      Tree.apply_args(node, :scope, done, fn
        %T{data: %Expr{}} = operand, done -> body(operand, kinds, done)
        arg, done -> {arg, done}
      end)

    args =
      case {op, args} do
        {:while, [initial, arg, condition, block]} ->
          [initial, arg, condition, __MODULE__.apply(block, kinds)]

        _ ->
          args
      end

    node = put_in(node.data.args, args)
    {node, Map.put(done, id, node.data)}
  end

  defp tie(expr, nodes, marked, kinds) do
    readers =
      for {_id, node} <- nodes, operand <- operands(node), reduce: %{} do
        readers -> Map.update(readers, operand.data.id, [node], &[node | &1])
      end

    # What each small result releases, by the id of what is released.
    releases =
      for {id, node} <- Enum.sort_by(nodes, &elem(&1, 0)),
          node.data.op in [:dot, :conv],
          :products in kinds or is_map_key(marked, id),
          source <- sources(node),
          bytes(source) > bytes(node),
          reduce: %{} do
        releases -> Map.update(releases, source.data.id, [node], &(&1 ++ [node]))
      end

    product_ties =
      for {source_id, small} <- Enum.sort_by(releases, &elem(&1, 0)),
          reader <- Enum.sort_by(Map.get(readers, source_id, []), & &1.data.id),
          not Enum.any?(small, &(&1.data.id == reader.data.id)),
          small = Enum.filter(small, &waits_for?(reader, &1)),
          do: {reader, source_id, small}

    values =
      if(:outputs in kinds, do: small_outputs(expr), else: []) ++
        for({_id, node} <- marked, node.data.op not in [:dot, :conv], do: node)

    output_ties = output_ties(Enum.uniq_by(values, & &1.data.id), nodes, readers)

    scopes = Composite.reduce(expr, %{}, &scopes(&1, :outside, Tree.scope_ids(expr), &2))

    # A reader waits for a small result unless that result depends on it,
    # directly or through the readers made to wait so far. The two are in
    # the same clause of a `cond`, or both outside of one: a reader made to
    # wait for a result of a clause would have that clause computed outside
    # of its `cond`, whether it is taken or not.
    {ties, _waits} =
      for {reader, source_id, small} <- output_ties ++ product_ties, reduce: {%{}, %{}} do
        {ties, waits} ->
          {first, waits} =
            Enum.reduce(small, {[], waits}, fn result, {first, waits} ->
              if scopes[result.data.id] != scopes[reader.data.id] or
                   depends?(result, reader.data.id, waits, %{}) |> elem(0) do
                {first, waits}
              else
                waits = Map.update(waits, reader.data.id, [result], &[result | &1])
                {[result | first], waits}
              end
            end)

          first = Enum.reverse(first)

          if first == [],
            do: {ties, waits},
            else: {Map.update(ties, {reader.data.id, source_id}, first, &(&1 ++ first)), waits}
      end

    if ties == %{} do
      expr
    else
      {expr, _rewritten} = Composite.traverse(expr, %{}, &rewrite(&1, ties, &2))
      expr
    end
  end

  # The clause of a `cond` each node is computed in, by id, or `:outside`
  # for a node that something outside of the clause reads too.
  defp scopes(%T{data: %Expr{id: id}}, _scope, _outside, scopes) when is_map_key(scopes, id),
    do: scopes

  defp scopes(%T{data: %Expr{id: id, op: op, args: args}} = node, scope, outside, scopes) do
    scope = if is_map_key(outside, id), do: :outside, else: scope
    scopes = Map.put(scopes, id, scope)

    case {op, args} do
      {:cond, [clauses, last]} ->
        [{true, last} | clauses]
        |> Enum.with_index()
        |> Enum.reduce(scopes, fn {{condition, body}, index}, scopes ->
          scopes =
            if is_struct(condition, T),
              do: scopes(condition, scope, outside, scopes),
              else: scopes

          Composite.reduce(body, scopes, &scopes(&1, {id, index}, outside, &2))
        end)

      _ ->
        Enum.reduce(operands(node), scopes, &scopes(&1, scope, outside, &2))
    end
  end

  @doc """
  The number of readers `apply/2` makes wait in `expr`.
  """
  def count(expr) do
    expr
    |> Composite.reduce(%{}, &collect/2)
    |> Enum.count(fn {_id, node} ->
      match?(%T{data: %Expr{op: :metadata, args: [_, %{barrier: true}]}}, node)
    end)
  end

  # What goes through a barrier has to be in memory. An element-wise reader
  # is merged with what it reads, so making it wait for a product would
  # put a result in memory that otherwise never is.
  defp waits_for?(%T{data: %Expr{op: reader}}, %T{data: %Expr{op: small}})
       when small in [:dot, :conv] and reader in @element_wise,
       do: false

  defp waits_for?(_reader, _small), do: true

  # What an operation holds in memory until it runs. A product reads its
  # operands as they are. An element-wise operation or a reduction is
  # merged with the element-wise operations before it, so it holds what
  # those start from.
  defp sources(%T{data: %Expr{op: op}} = node) when op in [:dot, :conv] do
    node |> operands() |> Enum.flat_map(&through_views/1) |> Enum.uniq_by(& &1.data.id)
  end

  defp sources(node) do
    {sources, _seen} = Enum.reduce(operands(node), {%{}, %{}}, &unmerged/2)
    Map.values(sources)
  end

  # The views of a tensor between a product and what it reads count as
  # read too, so that an operation that reads the same view waits. The
  # barriers and other metadata on the way do not.
  defp through_views(%T{data: %Expr{op: op}} = node) when op in @views do
    below = node |> passed_on() |> Enum.flat_map(&through_views/1)
    if op in [:elem, :metadata], do: below, else: [node | below]
  end

  defp through_views(%T{data: %Expr{op: op}}) when op in @inputs, do: []
  defp through_views(node), do: [node]

  # With `:outputs`, an output of the program that is smaller than what it
  # is computed from is finished before anything it does not need is
  # started. The operations it does not need that read only what it needs,
  # or inputs, are where the rest of the program starts: what reads them
  # waits for the output.
  defp small_outputs(expr) do
    expr
    |> Composite.reduce([], &[&1 | &2])
    |> Enum.filter(fn %T{data: %Expr{op: op}} = output ->
      op in @element_wise and Enum.any?(sources(output), &(bytes(&1) > bytes(output)))
    end)
  end

  # A result marked as one to compute early that is not a product is held
  # to the same rule.
  defp output_ties([], _nodes, _readers), do: []

  defp output_ties(values, nodes, readers) do
    fixed = Enum.reduce(nodes, %{}, fn {_id, node}, fixed -> fixed(node, fixed) end)
    sorted = Enum.sort_by(nodes, &elem(&1, 0))

    for value <- values,
        needed = collect(value, %{}),
        {id, %T{data: %Expr{op: op}} = start} <- sorted,
        not is_map_key(needed, id),
        op not in @inputs,
        not fixed[id],
        Enum.all?(operands(start), &(is_map_key(needed, &1.data.id) or fixed[&1.data.id])),
        # A barrier is a tuple, and it is its elements that are read.
        start <- if(match?({:tuple, _}, start.type), do: Map.get(readers, id, []), else: [start]),
        reader <- Enum.sort_by(Map.get(readers, start.data.id, []), & &1.data.id),
        do: {reader, start.data.id, [value]}
  end

  # Whether each node under `node` is computed from no parameter, by id.
  defp fixed(%T{data: %Expr{id: id}}, fixed) when is_map_key(fixed, id), do: fixed

  defp fixed(%T{data: %Expr{id: id, op: :parameter}}, fixed), do: Map.put(fixed, id, false)

  defp fixed(%T{data: %Expr{id: id}} = node, fixed) do
    operands = operands(node)
    fixed = Enum.reduce(operands, fixed, &fixed/2)
    Map.put(fixed, id, Enum.all?(operands, &fixed[&1.data.id]))
  end

  # What a view or a merged operation is computed from. An element of a
  # barrier is the one tensor that went in at its position, and not the
  # others that share the barrier.
  defp passed_on(%T{
         data: %Expr{
           op: :elem,
           args: [%T{data: %Expr{op: :metadata, args: [tuple, %{barrier: true}]}}, index]
         }
       })
       when is_tuple(tuple),
       do: [elem(tuple, index)]

  defp passed_on(node), do: operands(node)

  defp unmerged(%T{data: %Expr{id: id, op: op}} = node, {sources, seen} = acc) do
    cond do
      is_map_key(seen, id) ->
        acc

      op in @inputs ->
        {sources, Map.put(seen, id, true)}

      op in @merged ->
        Enum.reduce(passed_on(node), {sources, Map.put(seen, id, true)}, &unmerged/2)

      true ->
        {Map.put(sources, id, node), Map.put(seen, id, true)}
    end
  end

  # Whether `node` is computed from the node with id `target`, given the
  # results some nodes already wait for.
  defp depends?(%T{data: %Expr{id: id}} = node, target, waits, seen) do
    cond do
      id == target ->
        {true, seen}

      is_map_key(seen, id) ->
        {false, seen}

      true ->
        Enum.reduce_while(
          operands(node) ++ Map.get(waits, id, []),
          {false, Map.put(seen, id, true)},
          fn operand, {false, seen} ->
            case depends?(operand, target, waits, seen) do
              {true, seen} -> {:halt, {true, seen}}
              {false, seen} -> {:cont, {false, seen}}
            end
          end
        )
    end
  end

  defp rewrite(%T{data: %Expr{id: id}} = node, _ties, rewritten) when is_map_key(rewritten, id),
    do: {%{node | data: Map.fetch!(rewritten, id)}, rewritten}

  defp rewrite(%T{data: %Expr{id: id}} = node, ties, rewritten) do
    {args, rewritten} =
      Tree.apply_args(node, :scope, rewritten, fn
        %T{data: %Expr{id: operand_id}} = operand, rewritten ->
          {new_operand, rewritten} = rewrite(operand, ties, rewritten)

          case ties do
            %{{^id, ^operand_id} => small} ->
              {new_small, rewritten} = Enum.map_reduce(small, rewritten, &rewrite(&1, ties, &2))

              tied =
                (new_small ++ [new_operand])
                |> List.to_tuple()
                |> Expr.metadata(%{barrier: true, inspect: :barrier})
                |> Tuple.to_list()
                |> List.last()

              {%{new_operand | data: tied.data}, rewritten}

            %{} ->
              {new_operand, rewritten}
          end

        arg, rewritten ->
          {arg, rewritten}
      end)

    node = put_in(node.data.args, args)
    {node, Map.put(rewritten, id, node.data)}
  end

  defp collect(%T{data: %Expr{id: id}} = node, nodes) do
    if is_map_key(nodes, id),
      do: nodes,
      else: Enum.reduce(operands(node), Map.put(nodes, id, node), &collect/2)
  end

  defp operands(node) do
    {_args, operands} =
      Tree.apply_args(node, :scope, [], fn
        %T{data: %Expr{}} = arg, operands -> {arg, [arg | operands]}
        arg, operands -> {arg, operands}
      end)

    Enum.uniq_by(operands, & &1.data.id)
  end

  defp bytes(%T{type: {:tuple, _}}), do: 0
  defp bytes(%T{type: {_, bits}, shape: shape}), do: div(Tuple.product(shape) * bits, 8)
end
