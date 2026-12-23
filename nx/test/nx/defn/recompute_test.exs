defmodule Nx.Defn.RecomputeTest do
  use ExUnit.Case, async: true

  import Nx.Defn
  alias Nx.Defn.Recompute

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

      for mode <- [:conservative, :aggressive] do
        plan = Recompute.plan(value, grads, mode: mode)
        assert plan.keep_bytes > 0
        assert Enum.all?(plan.keep, &(&1.data.op == :dot))
        assert plan.keep_bytes <= plan.read_bytes
      end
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

    test "never keeps an element-wise result with merged_keep_cost: :infinity",
         %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads, recompute_price: 10.0, merged_keep_cost: :infinity)
      assert Enum.all?(plan.keep, &(&1.data.op == :dot))
      assert :tanh in ops(plan.again)
    end

    test "keeps an element-wise result less readily as merged_keep_cost grows",
         %{value: value, grads: grads} do
      keeps_tanh? = fn cost ->
        plan = Recompute.plan(value, grads, recompute_price: 0.6, merged_keep_cost: cost)
        :tanh in ops(plan.keep)
      end

      assert keeps_tanh?.(1)
      refute keeps_tanh?.(4)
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
    test "never keeps a dot marked with recompute/1, whatever the mode or the price",
         %{x: x, w: w} do
      {value, grads} = Nx.Defn.debug_expr(&first_dot_recomputed/3).(x, w, w)

      for opts <- [[], [mode: :aggressive], [recompute_price: 0.4], [recompute_price: 10.0]] do
        plan = Recompute.plan(value, grads, opts)
        assert Enum.count(plan.keep, &(&1.data.op == :dot)) <= 1

        assert Enum.count(plan.keep, &(&1.data.op == :dot)) +
                 Enum.count(plan.keep, &(&1.data.op == :tanh)) >= 1
      end

      # Nothing else may be kept in its place when element-wise results are
      # never kept, so the dot runs again.
      plan = Recompute.plan(value, grads, recompute_price: 10.0, merged_keep_cost: :infinity)
      assert ops(plan.keep) == [:dot]
      assert Enum.count(plan.again, &(&1.data.op == :dot)) == 1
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
    # dots of the gradient itself, so dropping a second one of four does not
    # lower the estimate.
    test "stops when no single drop lowers the estimate", %{value: value, grads: grads} do
      plan = Recompute.plan(value, grads)
      smallest = Recompute.plan(value, grads, memory_budget: 0)

      assert smallest.estimated_peak < plan.estimated_peak
      assert smallest.estimated_peak > 0
      assert Enum.count(smallest.keep, &(&1.data.op == :dot)) == 3
      assert Recompute.plan(value, grads, memory_budget: 1).keep == smallest.keep
    end

    # The default order drops the first layers, which the gradient then
    # computes again in a row. The spread order leaves a kept dot between
    # the ones it drops.
    test "drops every second dot with budget_order: :spread" do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({6, 4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&six_layers/2).(x, w)
      budget = Recompute.plan(value, grads).estimated_peak - 2 * 1024

      layer = fn dot ->
        Enum.count(Nx.Defn.Tree.scope_ids(dot), fn {_id, op} -> op == :dot end)
      end

      kept = fn plan -> plan.keep |> Enum.filter(&(&1.data.op == :dot)) |> Enum.map(layer) end

      in_a_row = Recompute.plan(value, grads, memory_budget: budget)
      assert Enum.sort(kept.(in_a_row)) == [3, 4, 5, 6]

      spread = Recompute.plan(value, grads, memory_budget: budget, budget_order: :spread)
      assert Enum.sort(kept.(spread)) == [2, 4, 5, 6]
    end

    # On these six layers no drop after the ones that leave the estimate as
    # it is lowers it.
    test "undoes the drops of :budget_flat_drops that lead to no lower estimate" do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({6, 4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&six_layers/2).(x, w)

      for order <- [:estimate, :spread] do
        stops = Recompute.plan(value, grads, memory_budget: 0, budget_order: order)

        goes_on =
          Recompute.plan(value, grads,
            memory_budget: 0,
            budget_order: order,
            budget_flat_drops: 2
          )

        assert goes_on.keep == stops.keep
        assert goes_on.estimated_peak == stops.estimated_peak
      end
    end

    test "drops less with :recompute_overhead" do
      x = Nx.iota({64, 4}, type: :f32)
      w = Nx.iota({6, 4, 4}, type: :f32)
      {value, grads} = Nx.Defn.debug_expr(&six_layers/2).(x, w)
      dots = fn plan -> Enum.count(plan.keep, &(&1.data.op == :dot)) end

      plain = Recompute.plan(value, grads, memory_budget: 0)
      careful = Recompute.plan(value, grads, memory_budget: 0, recompute_overhead: 3.0)

      assert dots.(careful) > dots.(plain)
      assert careful.estimated_peak > plain.estimated_peak

      # Nothing is computed again without a budget, so nothing is added.
      assert Recompute.plan(value, grads, recompute_overhead: 3.0).estimated_peak ==
               Recompute.plan(value, grads).estimated_peak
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

      # Favors shared copies with the value tied, whatever the estimate.
      measure = fn options ->
        send(self(), {:measured, options})
        if options[:copies] == :shared and options[:tie_value] == true, do: 10, else: 100
      end

      found = Recompute.search(traced_value, traced_grads, measure: measure, max_measured: 6)

      assert found.memory == 10
      assert found.options[:copies] == :shared
      assert found.options[:tie_value] == true
      assert length(found.measured) == 6
      for _ <- 1..6, do: assert_received({:measured, _options})
      refute_received {:measured, _options}

      {value, grad} = Nx.Defn.value_and_grad(w, layers)
      {new_value, new_grad} = Recompute.value_and_grad(w, layers, found.options)
      Nx.Testing.assert_all_close(new_value, value)
      Nx.Testing.assert_all_close(new_grad, grad)
    end

    test "search/3 keeps the fastest candidate that fits the budget",
         %{value: value, grads: grads} do
      # Memory falls and time rises with each tie.
      measure = fn options ->
        cond do
          options[:tie_gradients] -> {40, 30}
          options[:tie_value] -> {50, 20}
          true -> {100, 10}
        end
      end

      found = Recompute.search(value, grads, measure: measure, memory_budget: 60)
      assert {found.memory, found.time} == {50, 20}
      assert found.options[:tie_value] == true
      refute found.options[:tie_gradients]

      found = Recompute.search(value, grads, measure: measure, memory_budget: 1000)
      assert {found.memory, found.time} == {100, 10}

      # Nothing fits, or no budget: the fastest of those near the least.
      found = Recompute.search(value, grads, measure: measure, memory_budget: 1)
      assert {found.memory, found.time} == {40, 30}

      found = Recompute.search(value, grads, measure: measure, memory_slack: 0.25)
      assert {found.memory, found.time} == {50, 20}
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

    test "matches Nx.Defn.value_and_grad/2 in both modes", %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      for mode <- [:conservative, :aggressive] do
        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1), mode: mode)

        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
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
          copies <- [:shared, :per_reader, :auto],
          extra <- [[], [whole_recomputations: true], [merged_keep_cost: :infinity]] do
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

    test "matches Nx.Defn.value_and_grad/2 with the value and the gradients tied",
         %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      barriers = fn opts ->
        fun = &Recompute.value_and_grad(&1, fn ws -> gelu_layers(x, ws) end, opts)
        {_value, grads} = Nx.Defn.debug_expr(fun).({w1, w2})
        grads |> inspect(limit: :infinity) |> String.split("barrier") |> length()
      end

      for base <- [[], [memory_budget: 0], [recompute_price: 0, copies: :per_reader]],
          ties <- [
            [tie_value: true],
            [tie_gradients: true],
            [tie_value: true, tie_gradients: true]
          ] do
        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1), base ++ ties)

        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
        assert barriers.(base ++ ties) > barriers.(base)
      end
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

      for opts <- [[], [mode: :aggressive], [recompute_price: 0.4, copies: :auto]] do
        {new_value, {new_grad1, new_grad2}} = Recompute.value_and_grad({w1, w2}, marked, opts)
        Nx.Testing.assert_all_close(new_value, value)
        Nx.Testing.assert_all_close(new_grad1, grad1)
        Nx.Testing.assert_all_close(new_grad2, grad2)
      end
    end

    test "matches Nx.Defn.value_and_grad/2 under a memory budget", %{x: x, w1: w1, w2: w2} do
      {value, {grad1, grad2}} = Nx.Defn.value_and_grad({w1, w2}, &gelu_layers(x, &1))

      for budget <- [0, 100, 1000], copies <- [:shared, :auto], order <- [:estimate, :spread] do
        {new_value, {new_grad1, new_grad2}} =
          Recompute.value_and_grad({w1, w2}, &gelu_layers(x, &1),
            memory_budget: budget,
            copies: copies,
            budget_order: order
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
