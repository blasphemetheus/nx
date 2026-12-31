defmodule EXLA.Defn.RecomputeTest do
  use EXLA.Case, async: true

  import Nx.Defn

  alias Nx.Defn.Recompute

  setup do
    Nx.default_backend(EXLA.Backend)
    :ok
  end

  defn gelu(h), do: h * 0.5 * (1.0 + Nx.erf(h / 1.4142135))

  defn layers(w, x) do
    x = gelu(Nx.dot(x, w[0]))
    x = gelu(Nx.dot(x, w[1]))
    x = gelu(Nx.dot(x, w[2]))
    x = gelu(Nx.dot(x, w[3]))
    Nx.sum(x)
  end

  defn with_cond(w, x) do
    h = Nx.tanh(Nx.dot(x, w[0]))
    h = if Nx.sum(h) > 0, do: Nx.dot(h, w[1]), else: Nx.dot(Nx.cos(h), w[2])
    Nx.sum(Nx.tanh(Nx.dot(Nx.tanh(h), w[3])))
  end

  defn with_while(w, x) do
    h = Nx.tanh(Nx.dot(x, w[0]))

    {h, _i} =
      while {h, i = 0}, i < 3 do
        {Nx.sin(h) * 0.5 + h, i + 1}
      end

    Nx.sum(Nx.tanh(Nx.dot(Nx.tanh(h), w[1])))
  end

  defn with_io_call(w, x) do
    h = Nx.tanh(Nx.dot(x, w[0]))
    h = Nx.io_call(h, :hidden)
    Nx.sum(Nx.tanh(Nx.dot(Nx.cos(h), w[1])))
  end

  defp random(shape, seed) do
    {tensor, _key} = Nx.Random.normal(Nx.Random.key(seed), 0.0, 0.2, shape: shape, type: :f32)
    tensor
  end

  defp temp_bytes(fun, args),
    do: EXLA.Executable.memory_stats(EXLA.to_executable(fun, args)).temp_size_in_bytes

  defp assert_same_gradient(loss, w, x, options) do
    {value, grad} = EXLA.jit(fn w, x -> Nx.Defn.value_and_grad(w, &loss.(&1, x)) end).(w, x)

    {new_value, new_grad} =
      EXLA.jit(fn w, x -> Recompute.value_and_grad(w, &loss.(&1, x), options) end).(w, x)

    assert_all_close(new_value, value, rtol: 1.0e-4)
    assert_all_close(new_grad, grad, rtol: 1.0e-4, atol: 1.0e-5)
  end

  @options [
    [],
    [recompute_price: 0.003],
    [recompute_price: 0.003, whole_recomputations: true],
    [recompute_price: 0],
    [copies: :per_reader],
    [memory_budget: 0],
    [memory_budget: 0, copies: :shared, mark_gradients: false],
    [memory_budget: 0, mark_value: false, mark_gradients: false]
  ]

  describe "value_and_grad/3" do
    test "matches Nx.Defn.value_and_grad/2" do
      w = random({4, 16, 16}, 1)
      x = random({32, 16}, 2)

      for options <- @options do
        assert_same_gradient(&layers/2, w, x, options)
      end
    end

    test "matches for a function with a cond, which runs once" do
      w = random({4, 16, 16}, 3)

      for options <- @options, x <- [random({32, 16}, 4), Nx.negate(random({32, 16}, 4))] do
        assert_same_gradient(&with_cond/2, w, x, options)
      end
    end

    test "matches for a function with a while, which runs once" do
      w = random({2, 16, 16}, 5)
      x = random({32, 16}, 6)

      for options <- @options do
        assert_same_gradient(&with_while/2, w, x, options)
      end
    end

    test "matches with vectorized variables and inputs" do
      w = random({4, 16, 16}, 9)
      x = random({32, 16}, 10)
      many_w = Nx.stack([w, Nx.negate(w), Nx.multiply(w, 2)]) |> Nx.vectorize(:weights)
      many_x = Nx.stack([x, Nx.multiply(x, 0.5)]) |> Nx.vectorize(:inputs)

      for options <- @options, {w, x} <- [{many_w, x}, {w, many_x}, {many_w, many_x}] do
        assert_same_gradient(&layers/2, w, x, options)
      end
    end

    test "runs an io_call once whatever is computed again" do
      w = random({4, 16, 16}, 11)
      x = random({32, 16}, 12)
      test = self()
      hooks = %{hidden: &send(test, {:hidden, &1})}

      for options <- @options do
        gradient = fn w, x -> Recompute.value_and_grad(w, &with_io_call(&1, x), options) end
        {_value, grad} = EXLA.jit(gradient, hooks: hooks).(w, x)

        assert_receive {:hidden, hidden}
        refute_receive {:hidden, _}, 20
        assert Nx.shape(hidden) == {32, 16}

        {_value, expected} =
          EXLA.jit(fn w, x -> Nx.Defn.value_and_grad(w, &with_io_call(&1, x)) end).(w, x)

        assert_all_close(grad, expected, rtol: 1.0e-4, atol: 1.0e-5)
      end
    end

    test "can be differentiated" do
      # f64, as an f32 dot on some GPUs is too coarse for a second derivative.
      w = Nx.as_type(random({4, 16, 16}, 13), :f64)
      x = Nx.as_type(random({32, 16}, 14), :f64)

      second = fn value_and_grad ->
        EXLA.jit(fn w, x ->
          Nx.Defn.grad(w, fn w ->
            {_value, grad} = value_and_grad.(w, &layers(&1, x))
            Nx.sum(Nx.multiply(grad, grad))
          end)
        end).(w, x)
      end

      expected = second.(&Nx.Defn.value_and_grad/2)

      for options <- @options do
        new = second.(&Recompute.value_and_grad(&1, &2, options))
        assert_all_close(new, expected, rtol: 1.0e-6, atol: 1.0e-8)
      end
    end

    # A dot of a layer is 2 MB. The plain gradient holds the results of the
    # four layers, and the copies of what is computed again are not merged
    # back into the results of the function.
    test "takes less memory than the plain gradient" do
      w = Nx.template({4, 256, 256}, :f32)
      x = Nx.template({2048, 256}, :f32)

      plain = temp_bytes(fn w, x -> Nx.Defn.value_and_grad(w, &layers(&1, x)) end, [w, x])
      cut = temp_bytes(fn w, x -> Recompute.value_and_grad(w, &layers(&1, x)) end, [w, x])

      assert cut < 0.8 * plain
    end

    test "orders the results the planner marks, unless told not to" do
      w = random({4, 8, 8}, 1)
      x = random({64, 8}, 2)
      options = [memory_budget: 0, mark_value: true, mark_gradients: true]
      gradient = fn w, x -> Recompute.value_and_grad(w, &layers(&1, x), options) end

      barriers = fn options ->
        EXLA.to_mlir_module(gradient, [w, x], options).mlir_module
        |> String.split("optimization_barrier")
        |> length()
      end

      assert barriers.([]) > barriers.(release_early: false)
      assert_same_gradient(&layers/2, w, x, options)
    end

    test "tells the planner whether it acts on marks" do
      w = random({4, 8, 8}, 1)
      x = random({64, 8}, 2)

      barriers = fn planner, compiler ->
        gradient = fn w, x ->
          Recompute.value_and_grad(w, &layers(&1, x), [memory_budget: 0] ++ planner)
        end

        EXLA.to_mlir_module(gradient, [w, x], compiler).mlir_module
        |> String.split("optimization_barrier")
        |> length()
      end

      marks = [mark_value: true, mark_gradients: true]
      none = [mark_value: false, mark_gradients: false]

      assert barriers.([], []) == barriers.(marks, [])
      assert barriers.([], []) > barriers.(none, [])
      assert barriers.([], release_early: false) == barriers.(none, release_early: false)
    end
  end

  describe "search/3" do
    test "finds options that take no more memory than the cut alone" do
      w = random({4, 128, 128}, 7)
      x = random({512, 128}, 8)

      gradient = fn options ->
        fn w, x -> Recompute.value_and_grad(w, &layers(&1, x), options) end
      end

      {value, gradients} =
        Nx.Defn.debug_expr(fn w, x -> Recompute.trace(w, &layers(&1, x)) end).(w, x)

      # The plans are estimated for the compiler that measures them.
      measure = &temp_bytes(gradient.(&1), [w, x])
      found = Recompute.search(value, gradients, measure: measure, compiler: EXLA)

      assert found.memory <= temp_bytes(gradient.([]), [w, x])
      assert found.memory == temp_bytes(gradient.(found.options), [w, x])
      assert_same_gradient(&layers/2, w, x, found.options)

      # With a budget between the two, it finds a plan that fits.
      budget = div(found.memory + temp_bytes(gradient.([]), [w, x]), 2)

      fits =
        Recompute.search(value, gradients,
          measure: measure,
          compiler: EXLA,
          memory_budget: budget
        )

      assert fits.memory <= budget
      assert_same_gradient(&layers/2, w, x, fits.options)
    end
  end

  describe "the :recompute option" do
    test "plans the gradients of a function that calls Nx.Defn.value_and_grad/2" do
      w = random({4, 128, 128}, 7)
      x = random({512, 128}, 8)
      step = fn w, x -> Nx.Defn.value_and_grad(w, &layers(&1, x)) end

      bytes =
        &EXLA.Executable.memory_stats(EXLA.to_executable(step, [w, x], &1)).temp_size_in_bytes

      assert bytes.(recompute: []) < bytes.([])
      assert bytes.(recompute: [memory_budget: 0]) < bytes.(recompute: [])

      {value, grad} = EXLA.jit(step).(w, x)

      for recompute <- [true, [], [memory_budget: 0], [recompute_price: 0]] do
        {new_value, new_grad} = EXLA.jit(step, recompute: recompute).(w, x)
        assert_all_close(new_value, value, rtol: 1.0e-4)
        assert_all_close(new_grad, grad, rtol: 1.0e-4, atol: 1.0e-5)
      end
    end

    test "EXLA.Defn.Recompute.search/3 finds the options for it" do
      w = random({4, 128, 128}, 7)
      x = random({512, 128}, 8)
      step = fn w, x -> Nx.Defn.value_and_grad(w, &layers(&1, x)) end

      bytes =
        &EXLA.Executable.memory_stats(EXLA.to_executable(step, [w, x], &1)).temp_size_in_bytes

      found = EXLA.Defn.Recompute.search(step, [w, x])
      assert found.memory <= bytes.(recompute: [])
      assert found.memory == bytes.(recompute: found.options)

      # It is what `true` compiles, and what a budget is searched under.
      assert bytes.(recompute: true) == found.memory
      budget = div(bytes.([]) * 3, 4)
      assert bytes.(recompute: {:search, memory_budget: budget}) <= budget

      # The same function and shapes are searched once.
      assert EXLA.Defn.Recompute.search(step, [Nx.to_template(w), Nx.to_template(x)]) == found

      fits = EXLA.Defn.Recompute.search(step, [w, x], memory_budget: div(bytes.([]) * 3, 4))
      assert fits.memory <= div(bytes.([]) * 3, 4)

      {value, grad} = EXLA.jit(step).(w, x)
      {new_value, new_grad} = EXLA.jit(step, recompute: found.options).(w, x)
      assert_all_close(new_value, value, rtol: 1.0e-4)
      assert_all_close(new_grad, grad, rtol: 1.0e-4, atol: 1.0e-5)

      # Two gradients are searched one after the other.
      two = fn w, x ->
        {Nx.Defn.grad(w, &layers(&1, x)), Nx.Defn.grad(w, &Nx.sum(Nx.cos(layers(&1, x))))}
      end

      two_bytes =
        &EXLA.Executable.memory_stats(EXLA.to_executable(two, [w, x], &1)).temp_size_in_bytes

      found = EXLA.Defn.Recompute.search(two, [w, x])
      assert {:each, [_, _]} = found.options
      assert [_, _] = found.searches
      assert found.memory == two_bytes.(recompute: found.options)
      assert found.memory <= two_bytes.(recompute: [])

      {grad1, grad2} = EXLA.jit(two).(w, x)
      {new_grad1, new_grad2} = EXLA.jit(two, recompute: found.options).(w, x)
      assert_all_close(new_grad1, grad1, rtol: 1.0e-4, atol: 1.0e-5)
      assert_all_close(new_grad2, grad2, rtol: 1.0e-4, atol: 1.0e-5)

      assert_raise ArgumentError, ~r/takes no gradient/, fn ->
        EXLA.Defn.Recompute.search(&Nx.add/2, [x, x])
      end

      # Compiled with the option, such a function is left as it is.
      assert_all_close(EXLA.jit(&Nx.add/2, recompute: true).(x, x), Nx.add(x, x))
    end

    test "leaves a gradient plain when no plan takes less" do
      x = random({512, 128}, 8)
      step = fn x -> Nx.Defn.grad(x, &Nx.sum(Nx.sin(&1))) end

      bytes = &EXLA.Executable.memory_stats(EXLA.to_executable(step, [x], &1)).temp_size_in_bytes

      found = EXLA.Defn.Recompute.search(step, [x])
      assert found.options == {:each, [false]}
      assert found.memory == bytes.([])
      assert bytes.(recompute: true) == bytes.([])
      assert_all_close(EXLA.jit(step, recompute: true).(x), EXLA.jit(step).(x))
    end

    # On a GPU the default plan of the two convolutions takes more than
    # their plain gradient, and on the host it takes less.
    test "keeps one plan for every gradient only if it takes less than the plain gradients" do
      kernels = random({2, 16, 16, 3, 3}, 3)
      images = random({8, 16, 32, 32}, 4)

      step = fn kernels, images ->
        Nx.Defn.grad(kernels, fn kernels ->
          hidden = Nx.sigmoid(Nx.conv(images, kernels[0], padding: :same))
          Nx.sum(Nx.sigmoid(Nx.conv(hidden, kernels[1], padding: :same)))
        end)
      end

      bytes =
        &EXLA.Executable.memory_stats(EXLA.to_executable(step, [kernels, images], &1)).temp_size_in_bytes

      plain = bytes.([])
      grad = EXLA.jit(step).(kernels, images)

      for plan <- @options do
        assert bytes.(recompute: plan) == min(bytes.(recompute: {:each, [plan]}), plain)

        new_grad = EXLA.jit(step, recompute: plan).(kernels, images)
        assert_all_close(new_grad, grad, rtol: 1.0e-4, atol: 1.0e-5)
      end
    end
  end
end
