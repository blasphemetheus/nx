defmodule Nx.Defn.RecomputeTest do
  use ExUnit.Case, async: true

  import Nx.Defn
  alias Nx.Defn.Recompute

  defmodule Activation do
    defstruct []
  end

  defp ops(nodes), do: nodes |> Enum.map(& &1.data.op) |> Enum.sort()

  describe "min_cut/3" do
    test "cuts the edges that limit the flow" do
      edges = [
        {:source, :a, 3},
        {:source, :b, 2},
        {:a, :b, 5},
        {:a, :sink, 2},
        {:b, :sink, 4}
      ]

      assert {5, reachable} = Recompute.min_cut(edges, :source, :sink)
      assert Map.keys(reachable) == [:source]
    end

    test "never cuts an edge of infinite capacity" do
      edges = [
        {:source, :a, :infinity},
        {:a, :b, 7},
        {:a, :c, 1},
        {:c, :b, :infinity},
        {:b, :sink, :infinity}
      ]

      assert {8, reachable} = Recompute.min_cut(edges, :source, :sink)
      assert reachable |> Map.keys() |> Enum.sort() == [:a, :source]
    end

    test "is zero when the sink cannot be reached" do
      assert {0, _} = Recompute.min_cut([{:source, :a, 4}, {:b, :sink, 4}], :source, :sink)
    end
  end

  defn two_cosines(a, b, c, d) do
    value_and_grad({a, b, c, d}, fn {a, b, c, d} ->
      Nx.sum(Nx.cos(Nx.cos(a + b + c + d)))
    end)
  end

  defn two_cosines_of_dot(a, b) do
    value_and_grad({a, b}, fn {a, b} -> Nx.sum(Nx.cos(Nx.cos(Nx.dot(a, b)))) end)
  end

  defn dense_layers(x, w1, w2) do
    value_and_grad({w1, w2}, fn {w1, w2} ->
      x |> Nx.dot(w1) |> Nx.tanh() |> Nx.dot(w2) |> Nx.tanh() |> Nx.sum()
    end)
  end

  defn cosine_then_tanh(x, w1, w2) do
    value_and_grad({w1, w2}, fn {w1, w2} ->
      x |> Nx.dot(w1) |> Nx.cos() |> Nx.tanh() |> Nx.dot(w2) |> Nx.sum()
    end)
  end

  describe "plan/3" do
    test "keeps nothing when everything the gradient reads is cheap to compute from the inputs" do
      t = Nx.iota({1000}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&two_cosines/4).(t, t, t, t)

      # The gradient reads the sum and the first cosine, 4000 bytes each.
      # Both can be computed again from the inputs, which are in memory anyway.
      plan = Recompute.plan(value, grads)
      assert ops(plan.read) == [:add, :cos]
      assert plan.read_bytes == 8000
      assert plan.keep == []
      assert plan.keep_bytes == 0
    end

    test "keeps the result of a dot and computes the cosine of it again" do
      t = Nx.iota({100, 100}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&two_cosines_of_dot/2).(t, t)

      plan = Recompute.plan(value, grads)
      assert ops(plan.read) == [:cos, :dot]
      assert plan.read_bytes == 80_000
      assert ops(plan.keep) == [:dot]
      assert plan.keep_bytes == 40_000
    end

    test "keeps the result of a dot, which is not computed again" do
      x = Nx.iota({8, 4}, type: :f32)
      w = Nx.iota({4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&dense_layers/3).(x, w, w)

      plan = Recompute.plan(value, grads)
      assert plan.keep_bytes > 0
      assert Enum.all?(plan.keep, &(&1.data.op == :dot))
      assert plan.keep_bytes <= plan.read_bytes
    end
  end

  describe "plan/3 with :recompute_price" do
    setup do
      x = Nx.iota({8, 4}, type: :f32)
      w = Nx.iota({4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&dense_layers/3).(x, w, w)
      %{value: value, grads: grads}
    end

    test "keeps only the inputs at a price of zero", %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads, recompute_price: 0)
      assert plan.keep == []
      assert :dot in ops(plan.again)
    end

    test "keeps everything the gradient reads at a high price", %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads, recompute_price: 10.0)
      assert plan.again == []
      assert ops(plan.keep) == ops(plan.read)
    end

    # Keeping a result costs its 40,000 bytes. Computing the dot again moves
    # 100 times that and the cosine twice, so at 0.4 the dot is kept and the
    # cosine of it is computed again.
    test "computes again what is cheap for its size in between" do
      t = Nx.iota({100, 100}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&two_cosines_of_dot/2).(t, t)

      plan = Recompute.plan(value, grads, recompute_price: 0.4)
      assert ops(plan.keep) == [:dot]
      assert ops(plan.again) == [:cos]
    end

    test "whole_recomputations keeps an element-wise result only next to a dot" do
      x = Nx.iota({8, 4}, type: :f32)
      w = Nx.iota({4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&cosine_then_tanh/3).(x, w, w)

      plan = Recompute.plan(value, grads, recompute_price: 10.0)
      assert :tanh in ops(plan.keep)

      # The cosine reads the dot, the tanh reads the cosine.
      plan = Recompute.plan(value, grads, recompute_price: 10.0, whole_recomputations: true)
      refute :tanh in ops(plan.keep)
      assert :tanh in ops(plan.again)
      assert Enum.all?(plan.keep, &(&1.data.op in [:dot, :cos]))
    end
  end

  defn first_dot_recomputed(x, w1, w2) do
    value_and_grad({w1, w2}, fn {w1, w2} ->
      x |> Nx.dot(w1) |> Recompute.recompute() |> Nx.tanh() |> Nx.dot(w2) |> Nx.tanh() |> Nx.sum()
    end)
  end

  defn first_tanh_kept(x, w1, w2) do
    value_and_grad({w1, w2}, fn {w1, w2} ->
      x |> Nx.dot(w1) |> Nx.tanh() |> Recompute.keep() |> Nx.dot(w2) |> Nx.tanh() |> Nx.sum()
    end)
  end

  describe "plan/3 with keep/1 and recompute/1" do
    setup do
      x = Nx.iota({8, 4}, type: :f32)
      w = Nx.iota({4, 4}, type: :f32)
      %{x: x, w: w}
    end

    test "keeps both dots and computes both tanh again without marks", %{x: x, w: w} do
      {value, grads} = Nx.Defn.debug_expr(&dense_layers/3).(x, w, w)
      plan = Recompute.plan(value, grads)
      assert ops(plan.keep) == [:dot, :dot]
      assert ops(plan.again) == [:tanh, :tanh]
    end

    # The gradient then needs the tanh of it, which is kept or computed
    # again from the inputs through the dot.
    test "never keeps a dot marked with recompute/1, whatever the price", %{x: x, w: w} do
      {value, grads} = Nx.Defn.debug_expr(&first_dot_recomputed/3).(x, w, w)

      for opts <- [[], [recompute_price: 0.4], [recompute_price: 10.0]] do
        plan = Recompute.plan(value, grads, opts)
        assert Enum.count(plan.keep, &(&1.data.op == :dot)) <= 1

        assert Enum.count(plan.keep, &(&1.data.op == :dot)) +
                 Enum.count(plan.keep, &(&1.data.op == :tanh)) >= 1
      end
    end

    # With the tanh kept, the gradient needs neither the dot before it nor
    # another run of the tanh.
    test "keeps a tanh marked with keep/1", %{x: x, w: w} do
      {value, grads} = Nx.Defn.debug_expr(&first_tanh_kept/3).(x, w, w)

      plan = Recompute.plan(value, grads)
      assert ops(plan.keep) == [:dot, :tanh]
      # The mark is a node of its own and counts as computed again.
      assert ops(plan.again) == [:metadata, :tanh]

      plan = Recompute.plan(value, grads, recompute_price: 0)
      assert ops(plan.keep) == [:tanh]
    end
  end

  defn four_layers(x, w) do
    value_and_grad(w, fn w ->
      x
      |> Nx.dot(w[0])
      |> Nx.tanh()
      |> Nx.dot(w[1])
      |> Nx.tanh()
      |> Nx.dot(w[2])
      |> Nx.tanh()
      |> Nx.dot(w[3])
      |> Nx.tanh()
      |> Nx.sum()
    end)
  end

  defn layers_in_cond(w, x, flag) do
    hidden =
      if flag > 0,
        do: Nx.tanh(Nx.dot(Nx.tanh(Nx.dot(x, w[0])), w[1])),
        else: Nx.tanh(Nx.dot(Nx.tanh(Nx.dot(x * 2, w[0])), w[1]))

    Nx.sum(hidden)
  end

  # The nodes under `expr` by id, those of the clauses of a `cond` included.
  defp node_ids(%Nx.Tensor{data: %Nx.Defn.Expr{id: id}} = expr, ids) do
    if is_map_key(ids, id) do
      ids
    else
      {_args, ids} =
        Nx.Defn.Tree.apply_args(expr, :scope, Map.put(ids, id, expr), fn
          %Nx.Tensor{data: %Nx.Defn.Expr{}} = arg, ids -> {arg, node_ids(arg, ids)}
          arg, ids -> {arg, ids}
        end)

      ids
    end
  end

  defn six_layers(x, w) do
    value_and_grad(w, fn w ->
      x
      |> Nx.dot(w[0])
      |> Nx.tanh()
      |> Nx.dot(w[1])
      |> Nx.tanh()
      |> Nx.dot(w[2])
      |> Nx.tanh()
      |> Nx.dot(w[3])
      |> Nx.tanh()
      |> Nx.dot(w[4])
      |> Nx.tanh()
      |> Nx.dot(w[5])
      |> Nx.tanh()
      |> Nx.sum()
    end)
  end

  describe "plan/3 with :memory_budget" do
    setup do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({4, 4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&four_layers/2).(x, w)
      %{value: value, grads: grads}
    end

    # Each dot is 1024 bytes and the cut keeps the four of them.
    test "changes nothing when the estimate already fits", %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads)
      assert Enum.count(plan.keep, &(&1.data.op == :dot)) == 4
      assert plan.estimated_peak >= 4 * 1024

      assert Recompute.plan(value, grads, memory_budget: plan.estimated_peak).keep == plan.keep
    end

    test "drops kept dots until the estimate fits", %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads)
      budget = plan.estimated_peak - 1024

      smaller = Recompute.plan(value, grads, memory_budget: budget)
      assert smaller.estimated_peak <= budget
      assert Enum.count(smaller.keep, &(&1.data.op == :dot)) == 3
      assert Enum.count(smaller.again, &(&1.data.op == :dot)) == 1
    end

    # A dot computed again is held while the gradient needs it, next to the
    # dots of the gradient itself, so the estimate stops falling while dots
    # are still kept.
    test "stops when no single drop lowers the estimate", %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads)
      smallest = Recompute.plan(value, grads, memory_budget: 0)

      assert smallest.estimated_peak < plan.estimated_peak
      assert smallest.estimated_peak > 0
      assert Enum.count(smallest.keep, &(&1.data.op == :dot)) in 1..3
      assert Recompute.plan(value, grads, memory_budget: 1).keep == smallest.keep
    end

    # Trying every kept result at each drop ends on the same estimate.
    test "drops: :best tries every kept result", %{value: value, grads: grads} do
      smallest = Recompute.plan(value, grads, memory_budget: 0)
      best = Recompute.plan(value, grads, memory_budget: 0, drops: :best)

      assert Enum.count(best.keep, &(&1.data.op == :dot)) in 1..3
      assert best.estimated_peak == smallest.estimated_peak
    end

    # The first layers are dropped first, which the gradient then computes
    # again in a row.
    test "drops the dots nearest the inputs first" do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({6, 4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&six_layers/2).(x, w)
      budget = Recompute.plan(value, grads).estimated_peak - 2 * 1024

      layer = fn dot ->
        Enum.count(Nx.Defn.Tree.scope_ids(dot), fn {_id, op} -> op == :dot end)
      end

      plan = Recompute.plan(value, grads, memory_budget: budget)
      kept = plan.keep |> Enum.filter(&(&1.data.op == :dot)) |> Enum.map(layer)
      assert Enum.sort(kept) == [3, 4, 5, 6]
    end

    test "never drops a result marked with keep/1" do
      x = Nx.iota({8, 4}, type: :f32)
      w = Nx.iota({4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&first_tanh_kept/3).(x, w, w)

      plan = Recompute.plan(value, grads, memory_budget: 0)
      assert :tanh in ops(plan.keep)
    end
  end

  describe "candidates/3 and search/3" do
    setup do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({6, 4, 4}, type: :f32) |> Nx.divide(100)
      layers = fn w -> Enum.reduce(0..5, x, &(&2 |> Nx.dot(w[&1]) |> Nx.tanh())) |> Nx.sum() end
      {value, grads} = Nx.Defn.debug_expr(&Recompute.trace(&1, layers)).(w)
      %{w: w, layers: layers, value: value, grads: grads}
    end

    test "candidates/3 lists options from the lowest estimate to the highest" do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({6, 4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&six_layers/2).(x, w)

      candidates = Recompute.candidates(value, grads)
      estimates = Enum.map(candidates, &elem(&1, 1))

      assert hd(estimates) == Enum.min(estimates)
      assert List.last(estimates) == Recompute.plan(value, grads).estimated_peak

      # Each is a budget the planner stops at with the estimate it names.
      for {options, estimate} <- candidates do
        assert Recompute.plan(value, grads, options).estimated_peak == estimate
        assert options[:copies] in [:auto, :shared]
      end
    end

    test "search/3 keeps the candidate measured to take the least", context do
      %{w: w, layers: layers, value: traced_value, grads: traced_grads} = context

      estimates =
        traced_value
        |> Recompute.candidates(traced_grads)
        |> Enum.map(&elem(&1, 1))
        |> Enum.uniq()

      # Favors the third estimate from the lowest.
      highest = Enum.at(estimates, 2)

      # One candidate of each estimate up to two past the third.
      with_budget = min(length(estimates), 5)

      measure = fn options ->
        send(self(), {:measured, options})
        if options[:memory_budget] == highest, do: 10, else: 100
      end

      found = Recompute.search(traced_value, traced_grads, measure: measure, starts: [[]])

      # One candidate of each estimate, the one with the default copies and
      # marks, up to two estimates past the one that took the least, and
      # then the plan without options.
      assert found.memory == 10
      assert found.options[:memory_budget] == highest
      assert length(found.measured) == with_budget + 1

      for _ <- 1..with_budget do
        assert_received {:measured, options}
        assert options[:copies] == :auto
        assert options[:mark_value] != false and options[:mark_gradients] != false
      end

      assert_received {:measured, []}
      refute_received {:measured, _options}

      # It stops after two that take no less than the first.
      same = Recompute.search(traced_value, traced_grads, measure: fn _ -> 100 end, starts: [[]])
      assert length(same.measured) == 4

      # The plan without options is kept when no candidate takes less.
      default_least = fn options -> if options == [], do: 10, else: 100 end
      default = Recompute.search(traced_value, traced_grads, measure: default_least)
      assert {default.options, default.memory} == {[], 10}

      {value, grad} = Nx.Defn.value_and_grad(w, layers)
      {new_value, new_grad} = Recompute.value_and_grad(w, layers, found.options)
      Nx.Testing.assert_all_close(new_value, value)
      Nx.Testing.assert_all_close(new_grad, grad)
    end

    test "search/3 keeps the fastest candidate that fits the budget",
         %{value: value, grads: grads} do
      # Memory falls and time rises when the gradients are marked.
      measure = fn options -> if options[:mark_gradients] == false, do: 50, else: 40 end

      time = fn options ->
        send(self(), {:timed, options})
        if options[:mark_gradients] == false, do: 20, else: 30
      end

      found = Recompute.search(value, grads, measure: measure, time: time, memory_budget: 60)
      assert {found.memory, found.time} == {50, 20}
      assert found.options[:mark_value] != false
      assert found.options[:mark_gradients] == false

      # Nothing fits, or no budget: the fastest of those near the least.
      found = Recompute.search(value, grads, measure: measure, time: time, memory_budget: 1)
      assert {found.memory, found.time} == {40, 30}

      found = Recompute.search(value, grads, measure: measure, time: time, memory_slack: 0.25)
      assert {found.memory, found.time} == {50, 20}
    end

    test "search/3 times only the candidates the memory leaves", %{value: value, grads: grads} do
      measure = fn options -> if options[:mark_gradients] == false, do: 50, else: 40 end

      time = fn options ->
        send(self(), {:timed, options})
        1
      end

      found = Recompute.search(value, grads, measure: measure, time: time, starts: [[]])
      timed = for {options, _estimate, _memory, time} <- found.measured, time, do: options

      assert length(found.measured) == 9
      assert length(timed) == 5
      assert Enum.all?(timed, &(&1[:mark_gradients] != false))
      for _ <- 1..5, do: assert_received({:timed, _options})
      refute_received {:timed, _options}
    end

    test "search/3 without a time measures only the default copies and marks",
         %{value: value, grads: grads} do
      estimates = value |> Recompute.candidates(grads) |> Enum.map(&elem(&1, 1))

      for budget <- [nil, Enum.max(estimates)] do
        found = Recompute.search(value, grads, measure: fn _ -> 50 end, memory_budget: budget)
        assert found.time == nil

        # The plan of each start as it is has no budget and is measured too.
        for {options, _estimate, _memory, _time} <- found.measured, options[:memory_budget] do
          assert options[:copies] == :auto
          assert options[:mark_value] != false and options[:mark_gradients] != false
        end
      end

      # Under a budget the first that fits is kept.
      found =
        Recompute.search(value, grads,
          measure: fn _ -> 50 end,
          memory_budget: 1.0e9,
          starts: [[]]
        )

      assert [_] = found.measured
    end

    test "search/3 with a budget measures from the plan that computes the least again",
         %{value: value, grads: grads} do
      # Every plan takes twice its estimate.
      measure = fn options -> 2 * options[:memory_budget] end
      estimates = value |> Recompute.candidates(grads) |> Enum.map(&elem(&1, 1))
      budget = round(1.5 * (Enum.min(estimates) + Enum.max(estimates)))

      found = Recompute.search(value, grads, measure: measure, memory_budget: budget)
      [{_options, first, _memory, _time} | _] = found.measured

      # It starts at the highest estimate under the budget and ends at the
      # highest that fits when doubled.
      assert first <= budget
      assert first >= 0.9 * (estimates |> Enum.filter(&(&1 <= budget)) |> Enum.max())
      assert found.memory <= budget

      assert found.memory >=
               0.9 * (estimates |> Enum.filter(&(2 * &1 <= budget)) |> Enum.max()) * 2

      assert found.memory > 2 * Enum.min(estimates)
    end

    test "search/3 follows the start that takes the least", %{value: value, grads: grads} do
      starts = [[], [recompute_price: 0]]
      measure = fn options -> if options[:recompute_price] == 0, do: 10, else: 100 end

      found = Recompute.search(value, grads, measure: measure, starts: starts)
      assert found.memory == 10
      assert found.options[:recompute_price] == 0

      # One candidate of the first start and the plan without options, and
      # the rest from the second.
      prices = for {options, _, _, _} <- found.measured, do: options[:recompute_price]
      assert Enum.count(prices, &is_nil/1) == 2
      assert Enum.count(prices, &(&1 == 0)) >= 1

      # Under a budget each start is measured down to a candidate that fits.
      found = Recompute.search(value, grads, measure: measure, starts: starts, memory_budget: 50)
      assert found.memory == 10
      assert Enum.any?(found.measured, fn {options, _, _, _} -> !options[:recompute_price] end)
    end

    test "search/3 measures starts that keep the same results once",
         %{value: value, grads: grads} do
      measure = fn _options -> 100 end
      once = Recompute.search(value, grads, measure: measure, starts: [[]])
      twice = Recompute.search(value, grads, measure: measure, starts: [[], []])
      assert length(twice.measured) == length(once.measured)

      # A cut option of the caller is the only start.
      found = Recompute.search(value, grads, measure: measure, recompute_price: 0)

      assert Enum.all?(found.measured, fn {options, _, _, _} -> options[:recompute_price] == 0 end)
    end

    test "search/3 without a time keeps what computes the least again",
         %{value: value, grads: grads} do
      found = Recompute.search(value, grads, measure: fn _options -> 100 end, max_measured: 40)

      works =
        for {options, _, _, nil} <- found.measured,
            do: Recompute.plan(value, grads, options).again_work

      assert found.time == nil
      assert length(Enum.uniq(works)) > 1
      assert Recompute.plan(value, grads, found.options).again_work == Enum.min(works)
    end

    test "search/3 passes over the candidates that grow the gradient past :max_growth",
         %{value: value, grads: grads} do
      measure = fn _options -> 100 end
      all = Recompute.search(value, grads, measure: measure)

      # Every candidate with a budget computes something again, so none
      # is left when the gradient may not grow, and the plans of the
      # starts as they are get measured alone.
      none = Recompute.search(value, grads, measure: measure, max_growth: 1)
      assert length(none.measured) < length(all.measured)
      assert Enum.all?(none.measured, fn {options, _, _, _} -> options[:memory_budget] == nil end)

      under_budget =
        Recompute.search(value, grads, measure: measure, max_growth: 1, memory_budget: 1)

      assert Enum.map(under_budget.measured, &elem(&1, 0)) ==
               Enum.map(none.measured, &elem(&1, 0))
    end
  end

  defp gelu_layers(x, {w1, w2}) do
    gelu = fn h ->
      Nx.multiply(h, Nx.multiply(0.5, Nx.add(1.0, Nx.erf(Nx.divide(h, 1.4142135)))))
    end

    x |> Nx.dot(w1) |> gelu.() |> Nx.dot(w2) |> gelu.() |> Nx.sum()
  end

  describe "value_and_grad/3" do
    setup do
      key = Nx.Random.key(7)
      {x, key} = Nx.Random.normal(key, shape: {6, 4})
      {w1, key} = Nx.Random.normal(key, shape: {4, 5})
      {w2, _key} = Nx.Random.normal(key, shape: {5, 3})
      %{x: x, w1: w1, w2: w2}
    end

    test "matches Nx.Defn.value_and_grad/2", %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      {new_value, {new_grad1, new_grad2}} =
        Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      Nx.Testing.assert_all_close(new_value, value)
      Nx.Testing.assert_all_close(new_grad1, grad1)
      Nx.Testing.assert_all_close(new_grad2, grad2)
    end

    test "is what the gradients of a function compiled with :recompute go through",
         %{x: x, w1: w1, w2: w2} do
      step = fn w1, w2 ->
        {loss, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))
        # A gradient with a transform, and one inside another.
        aux = Nx.Defn.grad(w2, fn w2 -> Nx.sum(Nx.Defn.grad(w1, &gelu_layers(x, {&1, w2}))) end)

        {_, with_transform} =
          Nx.Defn.value_and_grad(w1, &{gelu_layers(x, {&1, w2}), w2}, &elem(&1, 0))

        {loss, grad1, grad2, aux, with_transform}
      end

      barriers = fn options ->
        Nx.Defn.jit(step, [compiler: Nx.Defn.Debug] ++ options).(w1, w2)
        |> inspect(limit: :infinity)
        |> String.split("barrier")
        |> length()
      end

      assert barriers.([]) == 1
      assert barriers.(recompute: false) == 1
      assert barriers.(recompute: true) > 1
      assert barriers.(recompute: [memory_budget: 0]) > barriers.(recompute: true)

      plain = Nx.Defn.jit(step).(w1, w2)

      for recompute <- [true, [memory_budget: 0], [recompute_price: 0, copies: :per_reader]] do
        planned = Nx.Defn.jit(step, recompute: recompute).(w1, w2)

        for {new, old} <- Enum.zip(Tuple.to_list(planned), Tuple.to_list(plain)) do
          Nx.Testing.assert_all_close(new, old)
        end
      end

      # Each gradient can be given its own options, in the order they are
      # found in the function.
      first = barriers.(recompute: {:each, [[memory_budget: 0]]})
      assert first > barriers.(recompute: true)
      assert first < barriers.(recompute: [memory_budget: 0])

      # A search lists its candidates from the gradients of the traced
      # function, in that order: the first takes two variables, the last
      # returns a tuple.
      traced = Nx.Defn.jit(step, compiler: Nx.Defn.Debug, recompute: true).(w1, w2)
      found = Recompute.gradients(traced)
      assert [{%Nx.Tensor{}, {%Nx.Tensor{}, %Nx.Tensor{}}}, _, _, _] = found
      assert {{%Nx.Tensor{}, %Nx.Tensor{}}, %Nx.Tensor{}} = List.last(found)

      # It plans them on that one traced function, each plan from the
      # gradients as they were traced.
      count = fn expr ->
        expr |> inspect(limit: :infinity) |> String.split("barrier") |> length()
      end

      budgeted = Recompute.apply(traced, memory_budget: 0)
      assert count.(budgeted) == barriers.(recompute: [memory_budget: 0])
      assert count.(Recompute.apply(budgeted, [])) == barriers.(recompute: true)
      assert count.(Recompute.apply(budgeted, {:each, [false, false, false, false]})) == 1
      assert length(Recompute.gradients(budgeted)) == 4
    end

    test "computes again in a clause of the gradient what a clause of a cond computes" do
      x = Nx.iota({64, 4}, type: :f32) |> Nx.divide(100)
      w = Nx.iota({2, 4, 4}, type: :f32) |> Nx.divide(100)
      step = fn w, x, flag -> Nx.Defn.value_and_grad(w, &layers_in_cond(&1, x, flag)) end

      # How many results of the clauses of the function the gradient reads.
      read_from_clauses = fn options ->
        {value, grad} =
          Nx.Defn.jit(step, [compiler: Nx.Defn.Debug] ++ options).(w, x, Nx.tensor(1))

        outside = Nx.Defn.Tree.scope_ids(value)
        read = node_ids(grad, %{})

        value
        |> node_ids(%{})
        |> Enum.count(fn {id, node} ->
          node.data.op in [:dot, :tanh, :multiply] and !outside[id] and is_map_key(read, id)
        end)
      end

      # A result both read has to be computed before the two `cond`s,
      # together with the clause that is not taken.
      assert read_from_clauses.([]) > 0
      assert read_from_clauses.(recompute: true) == 0
      assert read_from_clauses.(recompute: [memory_budget: 0]) == 0
      assert read_from_clauses.(recompute: [recompute_price: 1.0e9]) == 0

      # The condition of the gradient does not wait for its clauses.
      {_value, %Nx.Tensor{data: %Nx.Defn.Expr{op: :cond, args: [[{condition, _}], _]}} = grad} =
        Nx.Defn.jit(step, compiler: Nx.Defn.Debug, recompute: {:each, [[memory_budget: 0]]}).(
          w,
          x,
          Nx.tensor(1)
        )

      assert map_size(node_ids(condition, %{})) < 6
      assert map_size(node_ids(grad, %{})) > 40

      for flag <- [Nx.tensor(1), Nx.tensor(-1)] do
        {value, grad} = Nx.Defn.jit(step).(w, x, flag)

        for options <- [[recompute: true], [recompute: [memory_budget: 0]]] do
          {new_value, new_grad} = Nx.Defn.jit(step, options).(w, x, flag)
          Nx.Testing.assert_all_close(new_value, value)
          Nx.Testing.assert_all_close(new_grad, grad)
        end
      end
    end

    test "computes again a block of element-wise operations", %{x: x, w1: w1, w2: w2} do
      gelu = fn _struct, h ->
        Nx.multiply(h, Nx.multiply(0.5, Nx.add(1.0, Nx.erf(Nx.divide(h, 1.4142135)))))
      end

      layers = fn activation ->
        fn w1, w2 ->
          Nx.Defn.value_and_grad({w1, w2}, fn {w1, w2} ->
            x |> Nx.dot(w1) |> activation.() |> Nx.dot(w2) |> activation.() |> Nx.sum()
          end)
        end
      end

      element_wise = layers.(&Nx.block(%Activation{}, [&1], nil, gelu))

      # The body of this one has a dot, which is not computed again.
      with_dot =
        layers.(
          &Nx.block(%Activation{}, [&1], nil, fn struct, h ->
            gelu.(struct, Nx.dot(h, Nx.transpose(h)) |> Nx.dot(h))
          end)
        )

      ops = fn step, options ->
        options = Keyword.put_new(options, :compiler, Nx.Defn.Debug)
        {value, grads} = Nx.Defn.jit(step, options).(w1, w2)

        [value | Tuple.to_list(grads)]
        |> Enum.reduce(%{}, &node_ids/2)
        |> Map.values()
        |> Enum.frequencies_by(& &1.data.op)
      end

      assert %{block: 2} = ops.(element_wise, [])
      refute is_map_key(ops.(element_wise, recompute: true), :block)
      assert %{block: 2} = ops.(with_dot, recompute: true)

      # A compiler that says which blocks it runs itself has the others
      # replaced by their bodies, whatever is in them.
      defmodule RunsBlocks do
        def __runs_block__(%Activation{}), do: true

        def __jit__(key, vars, fun, args_list, opts),
          do: Nx.Defn.Debug.__jit__(key, vars, fun, args_list, opts)
      end

      defmodule RunsNoBlock do
        def __runs_block__(%Activation{}), do: false

        def __jit__(key, vars, fun, args_list, opts),
          do: Nx.Defn.Debug.__jit__(key, vars, fun, args_list, opts)
      end

      assert %{block: 2} = ops.(element_wise, recompute: true, compiler: RunsBlocks)
      refute is_map_key(ops.(with_dot, recompute: true, compiler: RunsNoBlock), :block)
      assert %{block: 2} = ops.(with_dot, compiler: RunsNoBlock)

      for step <- [element_wise, with_dot] do
        {value, {grad1, grad2}} = Nx.Defn.jit(step).(w1, w2)

        for options <- [[recompute: true], [recompute: [memory_budget: 0]]] do
          {new_value, {new_grad1, new_grad2}} = Nx.Defn.jit(step, options).(w1, w2)
          Nx.Testing.assert_all_close(new_value, value)
          Nx.Testing.assert_all_close(new_grad1, grad1)
          Nx.Testing.assert_all_close(new_grad2, grad2)
        end
      end
    end

    test "matches when everything the gradient reads is computed again" do
      t = Nx.tensor([0.1, 0.2, 0.3])
      fun = fn {a, b} -> Nx.sum(Nx.cos(Nx.cos(Nx.add(a, b)))) end

      {value, {grad_a, grad_b}} = Nx.Defn.value_and_grad({t, t}, fun)
      {new_value, {new_grad_a, new_grad_b}} = Recompute.value_and_grad({t, t}, fun)

      Nx.Testing.assert_all_close(new_value, value)
      Nx.Testing.assert_all_close(new_grad_a, grad_a)
      Nx.Testing.assert_all_close(new_grad_b, grad_b)
    end

    test "matches Nx.Defn.value_and_grad/2 for every price and way of copying",
         %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      for price <- [0, 0.003, 0.4, 10.0],
          copies <- [:shared, :per_reader, :auto, :held],
          extra <- [[], [whole_recomputations: true]] do
        opts = [recompute_price: price, copies: copies] ++ extra

        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1), opts)

        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    # At a price of zero the dots are computed again too. Several operations
    # of the gradient read the first one.
    test "copies: :per_reader repeats a dot that :shared and :auto compute again once",
         %{x: x, w1: w1, w2: w2} do
      dots = fn opts ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, opts)
        {_value, grads} = Nx.Defn.debug_expr(fun).({w1, w2})
        grads |> inspect(limit: :infinity) |> String.split(" dot ") |> length()
      end

      shared = dots.(recompute_price: 0, copies: :shared)
      assert dots.(recompute_price: 0, copies: :auto) == shared
      assert dots.(recompute_price: 0, copies: :per_reader) > shared
    end

    test "copies: :auto repeats an element-wise operation that :shared computes again once",
         %{x: x, w1: w1, w2: w2} do
      erfs = fn opts ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, opts)
        {_value, grads} = Nx.Defn.debug_expr(fun).({w1, w2})
        grads |> inspect(limit: :infinity) |> String.split(" erf ") |> length()
      end

      assert erfs.(recompute_price: 0, copies: :auto) > erfs.(recompute_price: 0, copies: :shared)
    end

    # Without a compiler to ask, element-wise operations are taken to be
    # merged into their readers and a dot to be held.
    test "copies: :held repeats what a compiler merges and shares what it holds",
         %{x: x, w1: w1, w2: w2} do
      count = fn opts, op ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, opts)
        {_value, grads} = Nx.Defn.debug_expr(fun).({w1, w2})
        grads |> inspect(limit: :infinity) |> String.split(" #{op} ") |> length()
      end

      shared = [recompute_price: 0, copies: :shared]
      held = [recompute_price: 0, copies: :held]
      assert count.(held, "erf") > count.(shared, "erf")
      assert count.(held, "dot") == count.(shared, "dot")
    end

    test "marks the value and the gradients of the weights as early", %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      count = fn opts, word ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, opts)

        Nx.Defn.debug_expr(fun).({w1, w2})
        |> inspect(limit: :infinity)
        |> String.split(word)
        |> length()
      end

      for base <- [[], [memory_budget: 0], [recompute_price: 0, copies: :per_reader]] do
        marks = base ++ [mark_value: true, mark_gradients: true]

        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1), marks)

        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)

        # The value and the gradient of each of the two weights. Marking
        # one alone marks fewer.
        assert count.(marks, ":early") == count.(base, ":early") + 3
        assert count.(base ++ [mark_value: true], ":early") == count.(base, ":early") + 1
        assert count.(marks, "barrier") == count.(base, "barrier")
      end
    end

    test "marks only for a compiler that acts on marks, unless told", %{x: x, w1: w1, w2: w2} do
      defmodule ActsOnMarks do
        def __early__(opts), do: Keyword.get(opts, :act, true)

        def __jit__(key, vars, fun, args_list, opts),
          do: Nx.Defn.Debug.__jit__(key, vars, fun, args_list, Keyword.delete(opts, :act))
      end

      marks = fn planner, compiler ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, planner)

        Nx.Defn.jit(fun, compiler).({w1, w2})
        |> inspect(limit: :infinity)
        |> String.split(":early")
        |> length()
      end

      assert marks.([], compiler: Nx.Defn.Debug) == 1
      assert marks.([], compiler: ActsOnMarks) == 4
      assert marks.([], compiler: ActsOnMarks, act: false) == 1
      assert marks.([mark_value: false, mark_gradients: false], compiler: ActsOnMarks) == 1
      assert marks.([mark_value: true, mark_gradients: true], compiler: Nx.Defn.Debug) == 4
    end

    test "a memory budget makes copies: :auto the default", %{x: x, w1: w1, w2: w2} do
      erfs = fn opts ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, opts)
        {_value, grads} = Nx.Defn.debug_expr(fun).({w1, w2})
        grads |> inspect(limit: :infinity) |> String.split(" erf ") |> length()
      end

      budget = [recompute_price: 0, memory_budget: 1_000_000]
      assert erfs.(budget) == erfs.(budget ++ [copies: :auto])
      assert erfs.(budget) > erfs.(budget ++ [copies: :shared])
    end

    test "matches Nx.Defn.value_and_grad/2 with results marked by keep/1 and recompute/1",
         %{x: x, w1: w1, w2: w2} do
      marked = fn {w1, w2} ->
        x
        |> Nx.dot(w1)
        |> Recompute.recompute()
        |> Nx.tanh()
        |> Recompute.keep()
        |> Nx.dot(w2)
        |> Recompute.recompute()
        |> Nx.tanh()
        |> Nx.sum()
      end

      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, marked)

      for opts <- [[], [recompute_price: 0.4, copies: :auto]] do
        {new_value, {new_grad1, new_grad2}} = Recompute.value_and_grad({w1, w2}, marked, opts)
        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    test "matches Nx.Defn.value_and_grad/2 under a memory budget", %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      for budget <- [0, 100, 1000], copies <- [:shared, :auto] do
        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1),
            memory_budget: budget,
            copies: copies
          )

        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    test "keep/1 and recompute/1 return a tensor that is not an expression as it is" do
      t = Nx.tensor([1.0, 2.0])
      assert Recompute.keep(t) == t
      assert Recompute.recompute(t) == t
    end

    @everything [
      [],
      [recompute_price: 0.0],
      [recompute_price: 0.003, whole_recomputations: true, copies: :per_reader],
      [mark_value: true, mark_gradients: true],
      [memory_budget: 0, mark_gradients: true]
    ]

    test "matches Nx.Defn.value_and_grad/2 with vectorized variables and inputs",
         %{x: x, w1: w1, w2: w2} do
      many_x = Nx.stack([x, Nx.multiply(x, 0.5)]) |> Nx.vectorize(:inputs)
      many_w1 = Nx.stack([w1, Nx.negate(w1), Nx.multiply(w1, 2)]) |> Nx.vectorize(:weights)

      for {x, w1} <- [{many_x, w1}, {x, many_w1}, {many_x, many_w1}], options <- @everything do
        {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1), options)

        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    test "runs a hook once whatever is computed again", %{x: x, w1: w1, w2: w2} do
      test = self()

      hooked = fn {w1, w2} ->
        hidden = x |> Nx.dot(w1) |> Nx.tanh()
        hidden = Nx.io_call(hidden, :hidden, &send(test, {:hidden, &1}))
        hidden |> Nx.cos() |> Nx.dot(w2) |> Nx.tanh() |> Nx.sum()
      end

      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, hooked)
      assert_received {:hidden, hidden}
      refute_received {:hidden, _}

      for options <- @everything do
        {new_value, {new_grad1, new_grad2}} = Recompute.value_and_grad({w1, w2}, hooked, options)
        assert_received {:hidden, new_hidden}
        refute_received {:hidden, _}

        Nx.Testing.assert_all_close(new_hidden, hidden)
        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    test "can be differentiated", %{x: x, w1: w1, w2: w2} do
      squared = fn {grad1, grad2} ->
        Nx.add(Nx.sum(Nx.pow(grad1, 2)), Nx.sum(Nx.pow(grad2, 2)))
      end

      {expected1, expected2} =
        Nx.Defn.grad({w1, w2}, fn weights ->
          {_value, grads} = Nx.Defn.value_and_grad(weights, &gelu_layers(x, &1))
          squared.(grads)
        end)

      for options <- @everything do
        {second1, second2} =
          Nx.Defn.grad({w1, w2}, fn weights ->
            {_value, grads} = Recompute.value_and_grad(weights, &gelu_layers(x, &1), options)
            squared.(grads)
          end)

        Nx.Testing.assert_all_close(second1, expected1)
        Nx.Testing.assert_all_close(second2, expected2)
      end
    end

    test "differentiates a function that takes a gradient", %{x: x, w1: w1, w2: w2} do
      penalty = fn {w1, w2} ->
        grad = Nx.Defn.grad(w2, &gelu_layers(x, {w1, &1}))
        Nx.sum(Nx.tanh(Nx.pow(grad, 2)))
      end

      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, penalty)

      for options <- @everything do
        {new_value, {new_grad1, new_grad2}} = Recompute.value_and_grad({w1, w2}, penalty, options)
        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    test "copies what it computes again and ties the copies with a barrier", %{
      x: x,
      w1: w1,
      w2: w2
    } do
      count = fn fun ->
        {_value, grads} = Nx.Defn.debug_expr(fun).({w1, w2})
        grads |> inspect(limit: :infinity) |> String.split("erf ") |> length()
      end

      plain = count.(&Nx.Defn.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end))
      again = count.(&Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end))
      assert again > plain

      {_value, grads} =
        Nx.Defn.debug_expr(&Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end)).(
          {w1, w2}
        )

      assert inspect(grads, limit: :infinity) =~ "barrier"
    end
  end
end
