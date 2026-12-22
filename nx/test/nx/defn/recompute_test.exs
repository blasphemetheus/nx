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
