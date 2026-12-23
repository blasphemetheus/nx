module {
  func.func public @main(%arg0: tensor<8xui8>, %arg1: tensor<8x1024x1024xf32>, %arg2: tensor<32768x1024xf32>) -> (tensor<f32>, tensor<8x1024x1024xf32>) {
    %cst = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %0 = stablehlo.slice %arg1 [0:1, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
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
    %11 = stablehlo.slice %arg1 [1:2, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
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
    %22 = stablehlo.slice %arg1 [2:3, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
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
    %33 = stablehlo.slice %arg1 [3:4, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %34 = stablehlo.reshape %33 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %35 = stablehlo.dot_general %32, %34, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %36 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %37 = stablehlo.divide %35, %36 : tensor<32768x1024xf32>
    %38 = chlo.erf %37 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %39 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %40 = stablehlo.add %39, %38 : tensor<32768x1024xf32>
    %41 = stablehlo.multiply %35, %40 : tensor<32768x1024xf32>
    %42 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %43 = stablehlo.multiply %42, %41 : tensor<32768x1024xf32>
    %44 = stablehlo.slice %arg1 [4:5, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %45 = stablehlo.reshape %44 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %46 = stablehlo.dot_general %43, %45, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %47 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %48 = stablehlo.divide %46, %47 : tensor<32768x1024xf32>
    %49 = chlo.erf %48 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %50 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %51 = stablehlo.add %50, %49 : tensor<32768x1024xf32>
    %52 = stablehlo.multiply %46, %51 : tensor<32768x1024xf32>
    %53 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %54 = stablehlo.multiply %53, %52 : tensor<32768x1024xf32>
    %55 = stablehlo.slice %arg1 [5:6, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %56 = stablehlo.reshape %55 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %57 = stablehlo.dot_general %54, %56, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %58 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %59 = stablehlo.divide %57, %58 : tensor<32768x1024xf32>
    %60 = chlo.erf %59 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %61 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %62 = stablehlo.add %61, %60 : tensor<32768x1024xf32>
    %63 = stablehlo.multiply %57, %62 : tensor<32768x1024xf32>
    %64 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %65 = stablehlo.multiply %64, %63 : tensor<32768x1024xf32>
    %66 = stablehlo.slice %arg1 [6:7, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %67 = stablehlo.reshape %66 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %68 = stablehlo.dot_general %65, %67, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %69 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %70 = stablehlo.divide %68, %69 : tensor<32768x1024xf32>
    %71 = chlo.erf %70 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %72 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %73 = stablehlo.add %72, %71 : tensor<32768x1024xf32>
    %74 = stablehlo.multiply %68, %73 : tensor<32768x1024xf32>
    %75 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %76 = stablehlo.multiply %75, %74 : tensor<32768x1024xf32>
    %77 = stablehlo.slice %arg1 [7:8, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %78 = stablehlo.reshape %77 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %79 = stablehlo.dot_general %76, %78, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %80 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %81 = stablehlo.divide %79, %80 : tensor<32768x1024xf32>
    %82 = chlo.erf %81 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %83 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %84 = stablehlo.add %83, %82 : tensor<32768x1024xf32>
    %85 = stablehlo.multiply %79, %84 : tensor<32768x1024xf32>
    %86 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %87 = stablehlo.multiply %86, %85 : tensor<32768x1024xf32>
    %cst_2 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %88 = stablehlo.reduce(%87 init: %cst_2) across dimensions = [0, 1] : (tensor<32768x1024xf32>, tensor<f32>) -> tensor<f32>
     reducer(%arg3: tensor<f32>, %arg4: tensor<f32>)  {
      %436 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %436 : tensor<f32>
    }
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %89 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<8x1024x1024xf32>
    %90 = stablehlo.optimization_barrier %79 : tensor<32768x1024xf32>
    %91 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %92 = stablehlo.divide %90, %91 : tensor<32768x1024xf32>
    %93 = chlo.erf %92 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %94 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %95 = stablehlo.add %94, %93 : tensor<32768x1024xf32>
    %96 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %97 = stablehlo.multiply %95, %96 : tensor<32768x1024xf32>
    %98:2 = stablehlo.optimization_barrier %88, %97 : tensor<f32>, tensor<32768x1024xf32>
    %99 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %100 = stablehlo.multiply %99, %98#1 : tensor<32768x1024xf32>
    %cst_4 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %101 = stablehlo.multiply %79, %96 : tensor<32768x1024xf32>
    %102:2 = stablehlo.optimization_barrier %88, %101 : tensor<f32>, tensor<32768x1024xf32>
    %103:2 = stablehlo.optimization_barrier %79, %102#1 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %104 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %105 = stablehlo.divide %103#0, %104 : tensor<32768x1024xf32>
    %106 = stablehlo.multiply %105, %105 : tensor<32768x1024xf32>
    %107 = stablehlo.negate %106 : tensor<32768x1024xf32>
    %108 = stablehlo.exponential %107 : tensor<32768x1024xf32>
    %109 = stablehlo.multiply %108, %103#1 : tensor<32768x1024xf32>
    %110 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %111 = stablehlo.multiply %110, %109 : tensor<32768x1024xf32>
    %112 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %113 = stablehlo.multiply %112, %111 : tensor<32768x1024xf32>
    %114 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %115 = stablehlo.divide %113, %114 : tensor<32768x1024xf32>
    %116 = stablehlo.add %100, %115 : tensor<32768x1024xf32>
    %117:2 = stablehlo.optimization_barrier %68, %116 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %118 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %119 = stablehlo.divide %117#0, %118 : tensor<32768x1024xf32>
    %120 = chlo.erf %119 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %121 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %122 = stablehlo.add %121, %120 : tensor<32768x1024xf32>
    %123 = stablehlo.multiply %117#0, %122 : tensor<32768x1024xf32>
    %124 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %125 = stablehlo.multiply %124, %123 : tensor<32768x1024xf32>
    %126 = stablehlo.dot_general %117#1, %125, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %127 = stablehlo.transpose %126, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %128 = stablehlo.broadcast_in_dim %127, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %129 = stablehlo.pad %128, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<7> : tensor<i32>
    %c_6 = stablehlo.constant dense<0> : tensor<i32>
    %130 = stablehlo.dynamic_update_slice %89, %129, %c, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %131 = stablehlo.dot_general %116, %78, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %132:2 = stablehlo.optimization_barrier %68, %131 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %133 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %134 = stablehlo.divide %132#0, %133 : tensor<32768x1024xf32>
    %135 = chlo.erf %134 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %136 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %137 = stablehlo.add %136, %135 : tensor<32768x1024xf32>
    %138 = stablehlo.multiply %137, %132#1 : tensor<32768x1024xf32>
    %139 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %140 = stablehlo.multiply %139, %138 : tensor<32768x1024xf32>
    %141 = stablehlo.multiply %68, %131 : tensor<32768x1024xf32>
    %142:2 = stablehlo.optimization_barrier %68, %141 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %143 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %144 = stablehlo.divide %142#0, %143 : tensor<32768x1024xf32>
    %145 = stablehlo.multiply %144, %144 : tensor<32768x1024xf32>
    %146 = stablehlo.negate %145 : tensor<32768x1024xf32>
    %147 = stablehlo.exponential %146 : tensor<32768x1024xf32>
    %148 = stablehlo.multiply %147, %142#1 : tensor<32768x1024xf32>
    %149 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %150 = stablehlo.multiply %149, %148 : tensor<32768x1024xf32>
    %151 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %152 = stablehlo.multiply %151, %150 : tensor<32768x1024xf32>
    %153 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %154 = stablehlo.divide %152, %153 : tensor<32768x1024xf32>
    %155 = stablehlo.add %140, %154 : tensor<32768x1024xf32>
    %156:2 = stablehlo.optimization_barrier %57, %155 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %157 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %158 = stablehlo.divide %156#0, %157 : tensor<32768x1024xf32>
    %159 = chlo.erf %158 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %160 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %161 = stablehlo.add %160, %159 : tensor<32768x1024xf32>
    %162 = stablehlo.multiply %156#0, %161 : tensor<32768x1024xf32>
    %163 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %164 = stablehlo.multiply %163, %162 : tensor<32768x1024xf32>
    %165 = stablehlo.dot_general %156#1, %164, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %166 = stablehlo.transpose %165, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %167 = stablehlo.broadcast_in_dim %166, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %168 = stablehlo.pad %167, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_7 = stablehlo.constant dense<6> : tensor<i32>
    %169 = stablehlo.dynamic_update_slice %89, %168, %c_7, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %170 = stablehlo.dot_general %155, %67, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %171:2 = stablehlo.optimization_barrier %57, %170 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %172 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %173 = stablehlo.divide %171#0, %172 : tensor<32768x1024xf32>
    %174 = chlo.erf %173 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %175 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %176 = stablehlo.add %175, %174 : tensor<32768x1024xf32>
    %177 = stablehlo.multiply %176, %171#1 : tensor<32768x1024xf32>
    %178 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %179 = stablehlo.multiply %178, %177 : tensor<32768x1024xf32>
    %180 = stablehlo.multiply %57, %170 : tensor<32768x1024xf32>
    %181:2 = stablehlo.optimization_barrier %57, %180 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %182 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %183 = stablehlo.divide %181#0, %182 : tensor<32768x1024xf32>
    %184 = stablehlo.multiply %183, %183 : tensor<32768x1024xf32>
    %185 = stablehlo.negate %184 : tensor<32768x1024xf32>
    %186 = stablehlo.exponential %185 : tensor<32768x1024xf32>
    %187 = stablehlo.multiply %186, %181#1 : tensor<32768x1024xf32>
    %188 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %189 = stablehlo.multiply %188, %187 : tensor<32768x1024xf32>
    %190 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %191 = stablehlo.multiply %190, %189 : tensor<32768x1024xf32>
    %192 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %193 = stablehlo.divide %191, %192 : tensor<32768x1024xf32>
    %194 = stablehlo.add %179, %193 : tensor<32768x1024xf32>
    %195 = stablehlo.dot_general %194, %56, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %196:3 = stablehlo.optimization_barrier %35, %45, %195 : tensor<32768x1024xf32>, tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %197 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %198 = stablehlo.divide %196#0, %197 : tensor<32768x1024xf32>
    %199 = chlo.erf %198 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %200 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %201 = stablehlo.add %200, %199 : tensor<32768x1024xf32>
    %202 = stablehlo.multiply %196#0, %201 : tensor<32768x1024xf32>
    %203 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %204 = stablehlo.multiply %203, %202 : tensor<32768x1024xf32>
    %205 = stablehlo.dot_general %204, %196#1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %206:2 = stablehlo.optimization_barrier %205, %194 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %207 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %208 = stablehlo.divide %206#0, %207 : tensor<32768x1024xf32>
    %209 = chlo.erf %208 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %210 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %211 = stablehlo.add %210, %209 : tensor<32768x1024xf32>
    %212 = stablehlo.multiply %206#0, %211 : tensor<32768x1024xf32>
    %213 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %214 = stablehlo.multiply %213, %212 : tensor<32768x1024xf32>
    %215 = stablehlo.dot_general %206#1, %214, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %216 = stablehlo.transpose %215, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %217 = stablehlo.broadcast_in_dim %216, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %218 = stablehlo.pad %217, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_8 = stablehlo.constant dense<5> : tensor<i32>
    %219 = stablehlo.dynamic_update_slice %89, %218, %c_8, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %220:2 = stablehlo.optimization_barrier %205, %195 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %221 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %222 = stablehlo.divide %220#0, %221 : tensor<32768x1024xf32>
    %223 = chlo.erf %222 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %224 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %225 = stablehlo.add %224, %223 : tensor<32768x1024xf32>
    %226 = stablehlo.multiply %225, %220#1 : tensor<32768x1024xf32>
    %227 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %228 = stablehlo.multiply %227, %226 : tensor<32768x1024xf32>
    %229 = stablehlo.multiply %205, %196#2 : tensor<32768x1024xf32>
    %230:2 = stablehlo.optimization_barrier %205, %229 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %231 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %232 = stablehlo.divide %230#0, %231 : tensor<32768x1024xf32>
    %233 = stablehlo.multiply %232, %232 : tensor<32768x1024xf32>
    %234 = stablehlo.negate %233 : tensor<32768x1024xf32>
    %235 = stablehlo.exponential %234 : tensor<32768x1024xf32>
    %236 = stablehlo.multiply %235, %230#1 : tensor<32768x1024xf32>
    %237 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %238 = stablehlo.multiply %237, %236 : tensor<32768x1024xf32>
    %239 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %240 = stablehlo.multiply %239, %238 : tensor<32768x1024xf32>
    %241 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %242 = stablehlo.divide %240, %241 : tensor<32768x1024xf32>
    %243 = stablehlo.add %228, %242 : tensor<32768x1024xf32>
    %244:2 = stablehlo.optimization_barrier %35, %243 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %245 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %246 = stablehlo.divide %244#0, %245 : tensor<32768x1024xf32>
    %247 = chlo.erf %246 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %248 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %249 = stablehlo.add %248, %247 : tensor<32768x1024xf32>
    %250 = stablehlo.multiply %244#0, %249 : tensor<32768x1024xf32>
    %251 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %252 = stablehlo.multiply %251, %250 : tensor<32768x1024xf32>
    %253 = stablehlo.dot_general %244#1, %252, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %254 = stablehlo.transpose %253, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %255 = stablehlo.broadcast_in_dim %254, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %256 = stablehlo.pad %255, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_9 = stablehlo.constant dense<4> : tensor<i32>
    %257 = stablehlo.dynamic_update_slice %89, %256, %c_9, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %258 = stablehlo.dot_general %243, %45, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %259:2 = stablehlo.optimization_barrier %35, %258 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %260 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %261 = stablehlo.divide %259#0, %260 : tensor<32768x1024xf32>
    %262 = chlo.erf %261 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %263 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %264 = stablehlo.add %263, %262 : tensor<32768x1024xf32>
    %265 = stablehlo.multiply %264, %259#1 : tensor<32768x1024xf32>
    %266 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %267 = stablehlo.multiply %266, %265 : tensor<32768x1024xf32>
    %268 = stablehlo.multiply %35, %258 : tensor<32768x1024xf32>
    %269:2 = stablehlo.optimization_barrier %35, %268 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %270 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %271 = stablehlo.divide %269#0, %270 : tensor<32768x1024xf32>
    %272 = stablehlo.multiply %271, %271 : tensor<32768x1024xf32>
    %273 = stablehlo.negate %272 : tensor<32768x1024xf32>
    %274 = stablehlo.exponential %273 : tensor<32768x1024xf32>
    %275 = stablehlo.multiply %274, %269#1 : tensor<32768x1024xf32>
    %276 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %277 = stablehlo.multiply %276, %275 : tensor<32768x1024xf32>
    %278 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %279 = stablehlo.multiply %278, %277 : tensor<32768x1024xf32>
    %280 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %281 = stablehlo.divide %279, %280 : tensor<32768x1024xf32>
    %282 = stablehlo.add %267, %281 : tensor<32768x1024xf32>
    %283 = stablehlo.dot_general %282, %34, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %284:5 = stablehlo.optimization_barrier %arg2, %arg1, %12, %23, %283 : tensor<32768x1024xf32>, tensor<8x1024x1024xf32>, tensor<1024x1024xf32>, tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %285 = stablehlo.slice %284#1 [0:1, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %286 = stablehlo.reshape %285 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %287 = stablehlo.dot_general %284#0, %286, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %288 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %289 = stablehlo.divide %287, %288 : tensor<32768x1024xf32>
    %290 = chlo.erf %289 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %291 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %292 = stablehlo.add %291, %290 : tensor<32768x1024xf32>
    %293 = stablehlo.multiply %287, %292 : tensor<32768x1024xf32>
    %294 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %295 = stablehlo.multiply %294, %293 : tensor<32768x1024xf32>
    %296 = stablehlo.dot_general %295, %284#2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %297 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %298 = stablehlo.divide %296, %297 : tensor<32768x1024xf32>
    %299 = chlo.erf %298 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %300 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %301 = stablehlo.add %300, %299 : tensor<32768x1024xf32>
    %302 = stablehlo.multiply %296, %301 : tensor<32768x1024xf32>
    %303 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %304 = stablehlo.multiply %303, %302 : tensor<32768x1024xf32>
    %305 = stablehlo.dot_general %304, %284#3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %306:2 = stablehlo.optimization_barrier %305, %282 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %307 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %308 = stablehlo.divide %306#0, %307 : tensor<32768x1024xf32>
    %309 = chlo.erf %308 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %310 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %311 = stablehlo.add %310, %309 : tensor<32768x1024xf32>
    %312 = stablehlo.multiply %306#0, %311 : tensor<32768x1024xf32>
    %313 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %314 = stablehlo.multiply %313, %312 : tensor<32768x1024xf32>
    %315 = stablehlo.dot_general %306#1, %314, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %316 = stablehlo.transpose %315, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %317 = stablehlo.broadcast_in_dim %316, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %318 = stablehlo.pad %317, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_10 = stablehlo.constant dense<3> : tensor<i32>
    %319 = stablehlo.dynamic_update_slice %89, %318, %c_10, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %320:2 = stablehlo.optimization_barrier %305, %283 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %321 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %322 = stablehlo.divide %320#0, %321 : tensor<32768x1024xf32>
    %323 = chlo.erf %322 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %324 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %325 = stablehlo.add %324, %323 : tensor<32768x1024xf32>
    %326 = stablehlo.multiply %325, %320#1 : tensor<32768x1024xf32>
    %327 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %328 = stablehlo.multiply %327, %326 : tensor<32768x1024xf32>
    %329 = stablehlo.multiply %305, %284#4 : tensor<32768x1024xf32>
    %330:2 = stablehlo.optimization_barrier %305, %329 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %331 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %332 = stablehlo.divide %330#0, %331 : tensor<32768x1024xf32>
    %333 = stablehlo.multiply %332, %332 : tensor<32768x1024xf32>
    %334 = stablehlo.negate %333 : tensor<32768x1024xf32>
    %335 = stablehlo.exponential %334 : tensor<32768x1024xf32>
    %336 = stablehlo.multiply %335, %330#1 : tensor<32768x1024xf32>
    %337 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %338 = stablehlo.multiply %337, %336 : tensor<32768x1024xf32>
    %339 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %340 = stablehlo.multiply %339, %338 : tensor<32768x1024xf32>
    %341 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %342 = stablehlo.divide %340, %341 : tensor<32768x1024xf32>
    %343 = stablehlo.add %328, %342 : tensor<32768x1024xf32>
    %344:2 = stablehlo.optimization_barrier %296, %343 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %345 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %346 = stablehlo.divide %344#0, %345 : tensor<32768x1024xf32>
    %347 = chlo.erf %346 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %348 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %349 = stablehlo.add %348, %347 : tensor<32768x1024xf32>
    %350 = stablehlo.multiply %344#0, %349 : tensor<32768x1024xf32>
    %351 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %352 = stablehlo.multiply %351, %350 : tensor<32768x1024xf32>
    %353 = stablehlo.dot_general %344#1, %352, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %354 = stablehlo.transpose %353, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %355 = stablehlo.broadcast_in_dim %354, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %356 = stablehlo.pad %355, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_11 = stablehlo.constant dense<2> : tensor<i32>
    %357 = stablehlo.dynamic_update_slice %89, %356, %c_11, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %358 = stablehlo.dot_general %343, %23, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %359:2 = stablehlo.optimization_barrier %296, %358 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %360 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %361 = stablehlo.divide %359#0, %360 : tensor<32768x1024xf32>
    %362 = chlo.erf %361 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %363 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %364 = stablehlo.add %363, %362 : tensor<32768x1024xf32>
    %365 = stablehlo.multiply %364, %359#1 : tensor<32768x1024xf32>
    %366 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %367 = stablehlo.multiply %366, %365 : tensor<32768x1024xf32>
    %368:2 = stablehlo.optimization_barrier %296, %358 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %369 = stablehlo.multiply %368#0, %368#1 : tensor<32768x1024xf32>
    %370:2 = stablehlo.optimization_barrier %296, %369 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %371 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %372 = stablehlo.divide %370#0, %371 : tensor<32768x1024xf32>
    %373 = stablehlo.multiply %372, %372 : tensor<32768x1024xf32>
    %374 = stablehlo.negate %373 : tensor<32768x1024xf32>
    %375 = stablehlo.exponential %374 : tensor<32768x1024xf32>
    %376 = stablehlo.multiply %375, %370#1 : tensor<32768x1024xf32>
    %377 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %378 = stablehlo.multiply %377, %376 : tensor<32768x1024xf32>
    %379 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %380 = stablehlo.multiply %379, %378 : tensor<32768x1024xf32>
    %381 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %382 = stablehlo.divide %380, %381 : tensor<32768x1024xf32>
    %383 = stablehlo.add %367, %382 : tensor<32768x1024xf32>
    %384:2 = stablehlo.optimization_barrier %287, %383 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %385 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %386 = stablehlo.divide %384#0, %385 : tensor<32768x1024xf32>
    %387 = chlo.erf %386 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %388 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %389 = stablehlo.add %388, %387 : tensor<32768x1024xf32>
    %390 = stablehlo.multiply %384#0, %389 : tensor<32768x1024xf32>
    %391 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %392 = stablehlo.multiply %391, %390 : tensor<32768x1024xf32>
    %393 = stablehlo.dot_general %384#1, %392, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %394 = stablehlo.transpose %393, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %395 = stablehlo.broadcast_in_dim %394, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %396 = stablehlo.pad %395, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_12 = stablehlo.constant dense<1> : tensor<i32>
    %397 = stablehlo.dynamic_update_slice %89, %396, %c_12, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %398 = stablehlo.dot_general %383, %12, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %399:2 = stablehlo.optimization_barrier %287, %398 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %400 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %401 = stablehlo.divide %399#0, %400 : tensor<32768x1024xf32>
    %402 = chlo.erf %401 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %403 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %404 = stablehlo.add %403, %402 : tensor<32768x1024xf32>
    %405 = stablehlo.multiply %404, %399#1 : tensor<32768x1024xf32>
    %406 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %407 = stablehlo.multiply %406, %405 : tensor<32768x1024xf32>
    %408:2 = stablehlo.optimization_barrier %287, %398 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %409 = stablehlo.multiply %408#0, %408#1 : tensor<32768x1024xf32>
    %410:2 = stablehlo.optimization_barrier %287, %409 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %411 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %412 = stablehlo.divide %410#0, %411 : tensor<32768x1024xf32>
    %413 = stablehlo.multiply %412, %412 : tensor<32768x1024xf32>
    %414 = stablehlo.negate %413 : tensor<32768x1024xf32>
    %415 = stablehlo.exponential %414 : tensor<32768x1024xf32>
    %416 = stablehlo.multiply %415, %410#1 : tensor<32768x1024xf32>
    %417 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %418 = stablehlo.multiply %417, %416 : tensor<32768x1024xf32>
    %419 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %420 = stablehlo.multiply %419, %418 : tensor<32768x1024xf32>
    %421 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %422 = stablehlo.divide %420, %421 : tensor<32768x1024xf32>
    %423 = stablehlo.add %407, %422 : tensor<32768x1024xf32>
    %424 = stablehlo.dot_general %423, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %425 = stablehlo.transpose %424, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %426 = stablehlo.broadcast_in_dim %425, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %427 = stablehlo.pad %426, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %428 = stablehlo.dynamic_update_slice %89, %427, %c_6, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %429 = stablehlo.add %397, %428 : tensor<8x1024x1024xf32>
    %430 = stablehlo.add %357, %429 : tensor<8x1024x1024xf32>
    %431 = stablehlo.add %319, %430 : tensor<8x1024x1024xf32>
    %432 = stablehlo.add %257, %431 : tensor<8x1024x1024xf32>
    %433 = stablehlo.add %219, %432 : tensor<8x1024x1024xf32>
    %434 = stablehlo.add %169, %433 : tensor<8x1024x1024xf32>
    %435 = stablehlo.add %130, %434 : tensor<8x1024x1024xf32>
    return %88, %435 : tensor<f32>, tensor<8x1024x1024xf32>
  }
}
