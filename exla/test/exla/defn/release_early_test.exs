defmodule EXLA.Defn.ReleaseEarlyTest do
  use EXLA.Case, async: true

  import Nx.Defn

  alias EXLA.Defn.ReleaseEarly

  setup do
    Nx.default_backend(EXLA.Backend)
    :ok
  end

  defn layers(w, x) do
    x = Nx.tanh(Nx.dot(x, w[0]))
    x = Nx.tanh(Nx.dot(x, w[1]))
    x = Nx.tanh(Nx.dot(x, w[2]))
    Nx.sum(x)
  end

  defn with_cond(w, x) do
    h = Nx.tanh(Nx.dot(x, w[0]))
    h = if Nx.sum(h) > 0, do: Nx.dot(h, w[1]), else: Nx.dot(Nx.cos(h), w[2])
    Nx.sum(Nx.tanh(h))
  end

  defn layers_in_cond(w, x, flag) do
    if flag > 0, do: layers(w, x), else: layers(w, x * 2)
  end

  defn with_while(w, x) do
    h = Nx.tanh(Nx.dot(x, w[0]))

    {h, _i} =
      while {h, i = 0}, i < 3 do
        {Nx.sin(h) * 0.5 + h, i + 1}
      end

    Nx.sum(Nx.tanh(Nx.dot(h, w[1])))
  end

  defp random(shape, seed) do
    {tensor, _key} = Nx.Random.normal(Nx.Random.key(seed), 0.0, 0.2, shape: shape, type: :f32)
    tensor
  end

  @kinds [true, [:products], [:outputs], [:products, :outputs]]

  describe "apply/2" do
    test "makes the other readers of what a small product reads wait for it" do
      w = random({3, 8, 8}, 1)
      x = random({64, 8}, 2)
      gradient = fn w, x -> Nx.Defn.value_and_grad(w, &layers(&1, x)) end
      expr = Nx.Defn.debug_expr(gradient).(w, x)

      assert ReleaseEarly.count(expr) == 0
      assert ReleaseEarly.count(ReleaseEarly.apply(expr, [:products])) > 0
    end

    test "makes an operation that reads the same view as a small product wait for it" do
      a = random({4, 16, 8}, 1)
      b = random({64, 4}, 2)

      # The product and the sine both read the reshaped tensor.
      fun = fn a, b ->
        flat = Nx.reshape(Nx.tanh(a), {64, 8})
        {Nx.dot(Nx.transpose(flat), b), Nx.dot(Nx.sin(flat), Nx.transpose(flat))}
      end

      expr = Nx.Defn.debug_expr(fun).(a, b)
      assert ReleaseEarly.count(ReleaseEarly.apply(expr, [:products])) > 0

      {tied_small, tied_other} = EXLA.jit(fun, release_early: [:products]).(a, b)
      {small, other} = EXLA.jit(fun).(a, b)
      assert_all_close(tied_small, small)
      assert_all_close(tied_other, other)
    end

    test "makes what a small output does not need wait for that output" do
      w = random({3, 8, 8}, 1)
      x = random({64, 8}, 2)
      gradient = fn w, x -> Nx.Defn.value_and_grad(w, &layers(&1, x)) end
      expr = Nx.Defn.debug_expr(gradient).(w, x)

      assert ReleaseEarly.count(ReleaseEarly.apply(expr, [:outputs])) > 0

      # A program with one output has nothing to hold back.
      value = Nx.Defn.debug_expr(&layers/2).(w, x)
      assert ReleaseEarly.apply(value, [:outputs]) == value
    end

    test "returns the expression as it is when nothing is smaller than what it reads" do
      a = random({8, 8}, 3)
      expr = Nx.Defn.debug_expr(fn a, b -> Nx.tanh(Nx.dot(a, b)) end).(a, a)
      assert ReleaseEarly.apply(expr, [:products, :outputs]) == expr
    end
  end

  describe "release_early:" do
    test "gives the same value and gradient" do
      w = random({3, 16, 16}, 4)

      for loss <- [&layers/2, &with_cond/2, &with_while/2],
          x <- [random({32, 16}, 5), Nx.negate(random({32, 16}, 5))] do
        gradient = fn w, x -> Nx.Defn.value_and_grad(w, &loss.(&1, x)) end
        {value, grad} = EXLA.jit(gradient).(w, x)

        for kinds <- @kinds do
          {new_value, new_grad} = EXLA.jit(gradient, release_early: kinds).(w, x)
          assert_all_close(new_value, value, rtol: 1.0e-4)
          assert_all_close(new_grad, grad, rtol: 1.0e-4, atol: 1.0e-5)
        end
      end
    end

    test "leaves the clauses of a cond inside it" do
      w = random({3, 16, 16}, 8)
      x = random({32, 16}, 9)
      gradient = fn w, x, flag -> Nx.Defn.value_and_grad(w, &layers_in_cond(&1, x, flag)) end

      # The products of the program that are not inside an `if`.
      outside = fn options ->
        %{mlir_module: text} = EXLA.to_mlir_module(gradient, [w, x, Nx.tensor(1)], options)

        {_depth, at_depth} =
          text
          |> String.split("\n")
          |> Enum.reduce({0, []}, fn line, {depth, at_depth} ->
            at_depth =
              Enum.reduce(["stablehlo.if", "stablehlo.dot_general"], at_depth, fn op, at_depth ->
                if line =~ op, do: [{op, depth} | at_depth], else: at_depth
              end)

            {depth + length(String.split(line, "{")) - length(String.split(line, "}")), at_depth}
          end)

        top = for {"stablehlo.if", depth} <- at_depth, reduce: nil, do: (top -> min(top, depth))
        Enum.count(at_depth, &(&1 == {"stablehlo.dot_general", top}))
      end

      # The gradient reads what both clauses compute, so they run before the
      # `cond`. With the plan each clause of the gradient computes its own.
      assert outside.([]) > 0
      assert outside.(recompute: true) == 0
      assert outside.(recompute: [memory_budget: 0]) == 0
      assert outside.(recompute: true, release_early: [:products, :outputs]) == 0

      for flag <- [Nx.tensor(1), Nx.tensor(-1)] do
        {value, grad} = EXLA.jit(gradient).(w, x, flag)

        for options <- [[recompute: true], [recompute: [memory_budget: 0]]] do
          {new_value, new_grad} = EXLA.jit(gradient, options).(w, x, flag)
          assert_all_close(new_value, value, rtol: 1.0e-4)
          assert_all_close(new_grad, grad, rtol: 1.0e-4, atol: 1.0e-5)
        end
      end
    end

    test "gives the same result when the expression is cached and compiled again" do
      w = random({3, 16, 16}, 6)
      x = random({32, 16}, 7)
      gradient = fn w, x -> Nx.Defn.value_and_grad(w, &layers(&1, x)) end

      {_value, grad} = EXLA.jit(gradient, release_early: true).(w, x)
      %{mlir_module: text} = EXLA.to_mlir_module(gradient, [w, x], release_early: true)
      %{mlir_module: plain} = EXLA.to_mlir_module(gradient, [w, x])

      assert text =~ "optimization_barrier"
      refute plain =~ "optimization_barrier"

      {_value, again} = EXLA.jit(gradient, release_early: true).(w, x)
      assert_all_close(again, grad)
    end
  end
end
