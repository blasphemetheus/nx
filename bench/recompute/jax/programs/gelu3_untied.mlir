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
      %155 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %155 : tensor<f32>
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
    %43 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %44 = stablehlo.multiply %43, %42 : tensor<32768x1024xf32>
    %cst_4 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %45 = stablehlo.multiply %24, %41 : tensor<32768x1024xf32>
    %46:2 = stablehlo.optimization_barrier %24, %45 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %47 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %48 = stablehlo.divide %46#0, %47 : tensor<32768x1024xf32>
    %49 = stablehlo.multiply %48, %48 : tensor<32768x1024xf32>
    %50 = stablehlo.negate %49 : tensor<32768x1024xf32>
    %51 = stablehlo.exponential %50 : tensor<32768x1024xf32>
    %52 = stablehlo.multiply %51, %46#1 : tensor<32768x1024xf32>
    %53 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %54 = stablehlo.multiply %53, %52 : tensor<32768x1024xf32>
    %55 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %56 = stablehlo.multiply %55, %54 : tensor<32768x1024xf32>
    %57 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %58 = stablehlo.divide %56, %57 : tensor<32768x1024xf32>
    %59 = stablehlo.add %44, %58 : tensor<32768x1024xf32>
    %60:2 = stablehlo.optimization_barrier %13, %59 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %61 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %62 = stablehlo.divide %60#0, %61 : tensor<32768x1024xf32>
    %63 = chlo.erf %62 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %64 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %65 = stablehlo.add %64, %63 : tensor<32768x1024xf32>
    %66 = stablehlo.multiply %60#0, %65 : tensor<32768x1024xf32>
    %67 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %68 = stablehlo.multiply %67, %66 : tensor<32768x1024xf32>
    %69 = stablehlo.dot_general %60#1, %68, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %70 = stablehlo.transpose %69, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %71 = stablehlo.broadcast_in_dim %70, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %72 = stablehlo.pad %71, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<2> : tensor<i32>
    %c_6 = stablehlo.constant dense<0> : tensor<i32>
    %73 = stablehlo.dynamic_update_slice %34, %72, %c, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %74:2 = stablehlo.optimization_barrier %arg1, %59 : tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %75 = stablehlo.slice %74#0 [2:3, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %76 = stablehlo.reshape %75 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %77 = stablehlo.dot_general %74#1, %76, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %78:2 = stablehlo.optimization_barrier %13, %77 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %79 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %80 = stablehlo.divide %78#0, %79 : tensor<32768x1024xf32>
    %81 = chlo.erf %80 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %82 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %83 = stablehlo.add %82, %81 : tensor<32768x1024xf32>
    %84 = stablehlo.multiply %83, %78#1 : tensor<32768x1024xf32>
    %85 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %86 = stablehlo.multiply %85, %84 : tensor<32768x1024xf32>
    %87 = stablehlo.multiply %13, %77 : tensor<32768x1024xf32>
    %88:2 = stablehlo.optimization_barrier %13, %87 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %89 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %90 = stablehlo.divide %88#0, %89 : tensor<32768x1024xf32>
    %91 = stablehlo.multiply %90, %90 : tensor<32768x1024xf32>
    %92 = stablehlo.negate %91 : tensor<32768x1024xf32>
    %93 = stablehlo.exponential %92 : tensor<32768x1024xf32>
    %94 = stablehlo.multiply %93, %88#1 : tensor<32768x1024xf32>
    %95 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %96 = stablehlo.multiply %95, %94 : tensor<32768x1024xf32>
    %97 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %98 = stablehlo.multiply %97, %96 : tensor<32768x1024xf32>
    %99 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %100 = stablehlo.divide %98, %99 : tensor<32768x1024xf32>
    %101 = stablehlo.add %86, %100 : tensor<32768x1024xf32>
    %102:2 = stablehlo.optimization_barrier %arg1, %101 : tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %103 = stablehlo.slice %102#0 [1:2, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %104 = stablehlo.reshape %103 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %105 = stablehlo.dot_general %102#1, %104, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %106:3 = stablehlo.optimization_barrier %arg2, %arg1, %105 : tensor<32768x1024xf32>, tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %107 = stablehlo.slice %106#1 [0:1, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %108 = stablehlo.reshape %107 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %109 = stablehlo.dot_general %106#0, %108, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %110:2 = stablehlo.optimization_barrier %109, %101 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %111 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %112 = stablehlo.divide %110#0, %111 : tensor<32768x1024xf32>
    %113 = chlo.erf %112 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %114 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %115 = stablehlo.add %114, %113 : tensor<32768x1024xf32>
    %116 = stablehlo.multiply %110#0, %115 : tensor<32768x1024xf32>
    %117 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %118 = stablehlo.multiply %117, %116 : tensor<32768x1024xf32>
    %119 = stablehlo.dot_general %110#1, %118, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %120 = stablehlo.transpose %119, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %121 = stablehlo.broadcast_in_dim %120, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %122 = stablehlo.pad %121, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_7 = stablehlo.constant dense<1> : tensor<i32>
    %123 = stablehlo.dynamic_update_slice %34, %122, %c_7, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %124:2 = stablehlo.optimization_barrier %109, %105 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %125 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %126 = stablehlo.divide %124#0, %125 : tensor<32768x1024xf32>
    %127 = chlo.erf %126 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %128 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %129 = stablehlo.add %128, %127 : tensor<32768x1024xf32>
    %130 = stablehlo.multiply %129, %124#1 : tensor<32768x1024xf32>
    %131 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %132 = stablehlo.multiply %131, %130 : tensor<32768x1024xf32>
    %133 = stablehlo.multiply %109, %106#2 : tensor<32768x1024xf32>
    %134:2 = stablehlo.optimization_barrier %109, %133 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %135 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %136 = stablehlo.divide %134#0, %135 : tensor<32768x1024xf32>
    %137 = stablehlo.multiply %136, %136 : tensor<32768x1024xf32>
    %138 = stablehlo.negate %137 : tensor<32768x1024xf32>
    %139 = stablehlo.exponential %138 : tensor<32768x1024xf32>
    %140 = stablehlo.multiply %139, %134#1 : tensor<32768x1024xf32>
    %141 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %142 = stablehlo.multiply %141, %140 : tensor<32768x1024xf32>
    %143 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %144 = stablehlo.multiply %143, %142 : tensor<32768x1024xf32>
    %145 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %146 = stablehlo.divide %144, %145 : tensor<32768x1024xf32>
    %147 = stablehlo.add %132, %146 : tensor<32768x1024xf32>
    %148 = stablehlo.dot_general %147, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %149 = stablehlo.transpose %148, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %150 = stablehlo.broadcast_in_dim %149, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %151 = stablehlo.pad %150, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %152 = stablehlo.dynamic_update_slice %34, %151, %c_6, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %153 = stablehlo.add %123, %152 : tensor<3x1024x1024xf32>
    %154 = stablehlo.add %73, %153 : tensor<3x1024x1024xf32>
    return %33, %154 : tensor<f32>, tensor<3x1024x1024xf32>
  }
}
