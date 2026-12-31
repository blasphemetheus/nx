module {
  func.func public @main(%arg0: tensor<8xui8>, %arg1: tensor<3x1024x1024xf32>, %arg2: tensor<32768x1024xf32>) -> (tensor<f32>, tensor<3x1024x1024xf32>) {
    %cst = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %0 = stablehlo.slice %arg1 [0:1, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %1 = stablehlo.reshape %0 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %2 = stablehlo.dot_general %arg2, %1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %cst_0 = stablehlo.constant dense<1.000000e+00> : tensor<f32>
    %cst_1 = stablehlo.constant dense<1.41421354> : tensor<f32>
    %3 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %4 = stablehlo.divide %2, %3 : tensor<32768x1024xf32>
    %5 = chlo.erf %4 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %6 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %7 = stablehlo.add %6, %5 : tensor<32768x1024xf32>
    %8 = stablehlo.multiply %2, %7 : tensor<32768x1024xf32>
    %9 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %10 = stablehlo.multiply %9, %8 : tensor<32768x1024xf32>
    %11 = stablehlo.slice %arg1 [1:2, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %12 = stablehlo.reshape %11 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %13 = stablehlo.dot_general %10, %12, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %14 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %15 = stablehlo.divide %13, %14 : tensor<32768x1024xf32>
    %16 = chlo.erf %15 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %17 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %18 = stablehlo.add %17, %16 : tensor<32768x1024xf32>
    %19 = stablehlo.multiply %13, %18 : tensor<32768x1024xf32>
    %20 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %21 = stablehlo.multiply %20, %19 : tensor<32768x1024xf32>
    %22 = stablehlo.slice %arg1 [2:3, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %23 = stablehlo.reshape %22 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %24 = stablehlo.dot_general %21, %23, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %25 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %26 = stablehlo.divide %24, %25 : tensor<32768x1024xf32>
    %27 = chlo.erf %26 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %28 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %29 = stablehlo.add %28, %27 : tensor<32768x1024xf32>
    %30 = stablehlo.multiply %24, %29 : tensor<32768x1024xf32>
    %31 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %32 = stablehlo.multiply %31, %30 : tensor<32768x1024xf32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %33 = stablehlo.reduce(%32 init: %cst_2) across dimensions = [0, 1] : (tensor<32768x1024xf32>, tensor<f32>) -> tensor<f32>
     reducer(%arg3: tensor<f32>, %arg4: tensor<f32>)  {
      %157 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %157 : tensor<f32>
    }
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %34 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<3x1024x1024xf32>
    %35 = stablehlo.optimization_barrier %24 : tensor<32768x1024xf32>
    %36 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %37 = stablehlo.divide %35, %36 : tensor<32768x1024xf32>
    %38 = chlo.erf %37 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %39 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %40 = stablehlo.add %39, %38 : tensor<32768x1024xf32>
    %41 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %42 = stablehlo.multiply %40, %41 : tensor<32768x1024xf32>
    %43:2 = stablehlo.optimization_barrier %33, %42 : tensor<f32>, tensor<32768x1024xf32>
    %44 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %45 = stablehlo.multiply %44, %43#1 : tensor<32768x1024xf32>
    %cst_4 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %46 = stablehlo.multiply %24, %41 : tensor<32768x1024xf32>
    %47:2 = stablehlo.optimization_barrier %33, %46 : tensor<f32>, tensor<32768x1024xf32>
    %48:2 = stablehlo.optimization_barrier %24, %47#1 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %49 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %50 = stablehlo.divide %48#0, %49 : tensor<32768x1024xf32>
    %51 = stablehlo.multiply %50, %50 : tensor<32768x1024xf32>
    %52 = stablehlo.negate %51 : tensor<32768x1024xf32>
    %53 = stablehlo.exponential %52 : tensor<32768x1024xf32>
    %54 = stablehlo.multiply %53, %48#1 : tensor<32768x1024xf32>
    %55 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %56 = stablehlo.multiply %55, %54 : tensor<32768x1024xf32>
    %57 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %58 = stablehlo.multiply %57, %56 : tensor<32768x1024xf32>
    %59 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %60 = stablehlo.divide %58, %59 : tensor<32768x1024xf32>
    %61 = stablehlo.add %45, %60 : tensor<32768x1024xf32>
    %62:2 = stablehlo.optimization_barrier %13, %61 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %63 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %64 = stablehlo.divide %62#0, %63 : tensor<32768x1024xf32>
    %65 = chlo.erf %64 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %66 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %67 = stablehlo.add %66, %65 : tensor<32768x1024xf32>
    %68 = stablehlo.multiply %62#0, %67 : tensor<32768x1024xf32>
    %69 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %70 = stablehlo.multiply %69, %68 : tensor<32768x1024xf32>
    %71 = stablehlo.dot_general %62#1, %70, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %72 = stablehlo.transpose %71, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %73 = stablehlo.broadcast_in_dim %72, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %74 = stablehlo.pad %73, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<2> : tensor<i32>
    %c_6 = stablehlo.constant dense<0> : tensor<i32>
    %75 = stablehlo.dynamic_update_slice %34, %74, %c, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %76:2 = stablehlo.optimization_barrier %arg1, %61 : tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %77 = stablehlo.slice %76#0 [2:3, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %78 = stablehlo.reshape %77 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %79 = stablehlo.dot_general %76#1, %78, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %80:2 = stablehlo.optimization_barrier %13, %79 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %81 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %82 = stablehlo.divide %80#0, %81 : tensor<32768x1024xf32>
    %83 = chlo.erf %82 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %84 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %85 = stablehlo.add %84, %83 : tensor<32768x1024xf32>
    %86 = stablehlo.multiply %85, %80#1 : tensor<32768x1024xf32>
    %87 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %88 = stablehlo.multiply %87, %86 : tensor<32768x1024xf32>
    %89 = stablehlo.multiply %13, %79 : tensor<32768x1024xf32>
    %90:2 = stablehlo.optimization_barrier %13, %89 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %91 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %92 = stablehlo.divide %90#0, %91 : tensor<32768x1024xf32>
    %93 = stablehlo.multiply %92, %92 : tensor<32768x1024xf32>
    %94 = stablehlo.negate %93 : tensor<32768x1024xf32>
    %95 = stablehlo.exponential %94 : tensor<32768x1024xf32>
    %96 = stablehlo.multiply %95, %90#1 : tensor<32768x1024xf32>
    %97 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %98 = stablehlo.multiply %97, %96 : tensor<32768x1024xf32>
    %99 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %100 = stablehlo.multiply %99, %98 : tensor<32768x1024xf32>
    %101 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %102 = stablehlo.divide %100, %101 : tensor<32768x1024xf32>
    %103 = stablehlo.add %88, %102 : tensor<32768x1024xf32>
    %104:2 = stablehlo.optimization_barrier %arg1, %103 : tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %105 = stablehlo.slice %104#0 [1:2, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %106 = stablehlo.reshape %105 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %107 = stablehlo.dot_general %104#1, %106, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %108:3 = stablehlo.optimization_barrier %arg2, %arg1, %107 : tensor<32768x1024xf32>, tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %109 = stablehlo.slice %108#1 [0:1, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %110 = stablehlo.reshape %109 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %111 = stablehlo.dot_general %108#0, %110, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %112:2 = stablehlo.optimization_barrier %111, %103 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %113 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %114 = stablehlo.divide %112#0, %113 : tensor<32768x1024xf32>
    %115 = chlo.erf %114 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %116 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %117 = stablehlo.add %116, %115 : tensor<32768x1024xf32>
    %118 = stablehlo.multiply %112#0, %117 : tensor<32768x1024xf32>
    %119 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %120 = stablehlo.multiply %119, %118 : tensor<32768x1024xf32>
    %121 = stablehlo.dot_general %112#1, %120, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %122 = stablehlo.transpose %121, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %123 = stablehlo.broadcast_in_dim %122, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %124 = stablehlo.pad %123, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_7 = stablehlo.constant dense<1> : tensor<i32>
    %125 = stablehlo.dynamic_update_slice %34, %124, %c_7, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %126:2 = stablehlo.optimization_barrier %111, %107 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %127 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %128 = stablehlo.divide %126#0, %127 : tensor<32768x1024xf32>
    %129 = chlo.erf %128 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %130 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %131 = stablehlo.add %130, %129 : tensor<32768x1024xf32>
    %132 = stablehlo.multiply %131, %126#1 : tensor<32768x1024xf32>
    %133 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %134 = stablehlo.multiply %133, %132 : tensor<32768x1024xf32>
    %135 = stablehlo.multiply %111, %108#2 : tensor<32768x1024xf32>
    %136:2 = stablehlo.optimization_barrier %111, %135 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %137 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %138 = stablehlo.divide %136#0, %137 : tensor<32768x1024xf32>
    %139 = stablehlo.multiply %138, %138 : tensor<32768x1024xf32>
    %140 = stablehlo.negate %139 : tensor<32768x1024xf32>
    %141 = stablehlo.exponential %140 : tensor<32768x1024xf32>
    %142 = stablehlo.multiply %141, %136#1 : tensor<32768x1024xf32>
    %143 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %144 = stablehlo.multiply %143, %142 : tensor<32768x1024xf32>
    %145 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %146 = stablehlo.multiply %145, %144 : tensor<32768x1024xf32>
    %147 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %148 = stablehlo.divide %146, %147 : tensor<32768x1024xf32>
    %149 = stablehlo.add %134, %148 : tensor<32768x1024xf32>
    %150 = stablehlo.dot_general %149, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %151 = stablehlo.transpose %150, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %152 = stablehlo.broadcast_in_dim %151, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %153 = stablehlo.pad %152, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %154 = stablehlo.dynamic_update_slice %34, %153, %c_6, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %155 = stablehlo.add %125, %154 : tensor<3x1024x1024xf32>
    %156 = stablehlo.add %75, %155 : tensor<3x1024x1024xf32>
    return %33, %156 : tensor<f32>, tensor<3x1024x1024xf32>
  }
}
