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
      %434 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %434 : tensor<f32>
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
    %98 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %99 = stablehlo.multiply %98, %97 : tensor<32768x1024xf32>
    %cst_4 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %100 = stablehlo.multiply %79, %96 : tensor<32768x1024xf32>
    %101:2 = stablehlo.optimization_barrier %79, %100 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %102 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %103 = stablehlo.divide %101#0, %102 : tensor<32768x1024xf32>
    %104 = stablehlo.multiply %103, %103 : tensor<32768x1024xf32>
    %105 = stablehlo.negate %104 : tensor<32768x1024xf32>
    %106 = stablehlo.exponential %105 : tensor<32768x1024xf32>
    %107 = stablehlo.multiply %106, %101#1 : tensor<32768x1024xf32>
    %108 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %109 = stablehlo.multiply %108, %107 : tensor<32768x1024xf32>
    %110 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %111 = stablehlo.multiply %110, %109 : tensor<32768x1024xf32>
    %112 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %113 = stablehlo.divide %111, %112 : tensor<32768x1024xf32>
    %114 = stablehlo.add %99, %113 : tensor<32768x1024xf32>
    %115:2 = stablehlo.optimization_barrier %68, %114 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %116 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %117 = stablehlo.divide %115#0, %116 : tensor<32768x1024xf32>
    %118 = chlo.erf %117 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %119 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %120 = stablehlo.add %119, %118 : tensor<32768x1024xf32>
    %121 = stablehlo.multiply %115#0, %120 : tensor<32768x1024xf32>
    %122 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %123 = stablehlo.multiply %122, %121 : tensor<32768x1024xf32>
    %124 = stablehlo.dot_general %115#1, %123, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %125 = stablehlo.transpose %124, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %126 = stablehlo.broadcast_in_dim %125, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %127 = stablehlo.pad %126, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<7> : tensor<i32>
    %c_6 = stablehlo.constant dense<0> : tensor<i32>
    %128 = stablehlo.dynamic_update_slice %89, %127, %c, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %129 = stablehlo.dot_general %114, %78, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %130:2 = stablehlo.optimization_barrier %68, %129 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %131 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %132 = stablehlo.divide %130#0, %131 : tensor<32768x1024xf32>
    %133 = chlo.erf %132 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %134 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %135 = stablehlo.add %134, %133 : tensor<32768x1024xf32>
    %136 = stablehlo.multiply %135, %130#1 : tensor<32768x1024xf32>
    %137 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %138 = stablehlo.multiply %137, %136 : tensor<32768x1024xf32>
    %139 = stablehlo.multiply %68, %129 : tensor<32768x1024xf32>
    %140:2 = stablehlo.optimization_barrier %68, %139 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %141 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %142 = stablehlo.divide %140#0, %141 : tensor<32768x1024xf32>
    %143 = stablehlo.multiply %142, %142 : tensor<32768x1024xf32>
    %144 = stablehlo.negate %143 : tensor<32768x1024xf32>
    %145 = stablehlo.exponential %144 : tensor<32768x1024xf32>
    %146 = stablehlo.multiply %145, %140#1 : tensor<32768x1024xf32>
    %147 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %148 = stablehlo.multiply %147, %146 : tensor<32768x1024xf32>
    %149 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %150 = stablehlo.multiply %149, %148 : tensor<32768x1024xf32>
    %151 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %152 = stablehlo.divide %150, %151 : tensor<32768x1024xf32>
    %153 = stablehlo.add %138, %152 : tensor<32768x1024xf32>
    %154:2 = stablehlo.optimization_barrier %57, %153 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %155 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %156 = stablehlo.divide %154#0, %155 : tensor<32768x1024xf32>
    %157 = chlo.erf %156 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %158 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %159 = stablehlo.add %158, %157 : tensor<32768x1024xf32>
    %160 = stablehlo.multiply %154#0, %159 : tensor<32768x1024xf32>
    %161 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %162 = stablehlo.multiply %161, %160 : tensor<32768x1024xf32>
    %163 = stablehlo.dot_general %154#1, %162, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %164 = stablehlo.transpose %163, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %165 = stablehlo.broadcast_in_dim %164, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %166 = stablehlo.pad %165, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_7 = stablehlo.constant dense<6> : tensor<i32>
    %167 = stablehlo.dynamic_update_slice %89, %166, %c_7, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %168 = stablehlo.dot_general %153, %67, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %169:2 = stablehlo.optimization_barrier %57, %168 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %170 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %171 = stablehlo.divide %169#0, %170 : tensor<32768x1024xf32>
    %172 = chlo.erf %171 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %173 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %174 = stablehlo.add %173, %172 : tensor<32768x1024xf32>
    %175 = stablehlo.multiply %174, %169#1 : tensor<32768x1024xf32>
    %176 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %177 = stablehlo.multiply %176, %175 : tensor<32768x1024xf32>
    %178 = stablehlo.multiply %57, %168 : tensor<32768x1024xf32>
    %179:2 = stablehlo.optimization_barrier %57, %178 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %180 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %181 = stablehlo.divide %179#0, %180 : tensor<32768x1024xf32>
    %182 = stablehlo.multiply %181, %181 : tensor<32768x1024xf32>
    %183 = stablehlo.negate %182 : tensor<32768x1024xf32>
    %184 = stablehlo.exponential %183 : tensor<32768x1024xf32>
    %185 = stablehlo.multiply %184, %179#1 : tensor<32768x1024xf32>
    %186 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %187 = stablehlo.multiply %186, %185 : tensor<32768x1024xf32>
    %188 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %189 = stablehlo.multiply %188, %187 : tensor<32768x1024xf32>
    %190 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %191 = stablehlo.divide %189, %190 : tensor<32768x1024xf32>
    %192 = stablehlo.add %177, %191 : tensor<32768x1024xf32>
    %193 = stablehlo.dot_general %192, %56, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %194:3 = stablehlo.optimization_barrier %35, %45, %193 : tensor<32768x1024xf32>, tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %195 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %196 = stablehlo.divide %194#0, %195 : tensor<32768x1024xf32>
    %197 = chlo.erf %196 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %198 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %199 = stablehlo.add %198, %197 : tensor<32768x1024xf32>
    %200 = stablehlo.multiply %194#0, %199 : tensor<32768x1024xf32>
    %201 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %202 = stablehlo.multiply %201, %200 : tensor<32768x1024xf32>
    %203 = stablehlo.dot_general %202, %194#1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %204:2 = stablehlo.optimization_barrier %203, %192 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %205 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %206 = stablehlo.divide %204#0, %205 : tensor<32768x1024xf32>
    %207 = chlo.erf %206 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %208 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %209 = stablehlo.add %208, %207 : tensor<32768x1024xf32>
    %210 = stablehlo.multiply %204#0, %209 : tensor<32768x1024xf32>
    %211 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %212 = stablehlo.multiply %211, %210 : tensor<32768x1024xf32>
    %213 = stablehlo.dot_general %204#1, %212, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %214 = stablehlo.transpose %213, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %215 = stablehlo.broadcast_in_dim %214, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %216 = stablehlo.pad %215, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_8 = stablehlo.constant dense<5> : tensor<i32>
    %217 = stablehlo.dynamic_update_slice %89, %216, %c_8, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %218:2 = stablehlo.optimization_barrier %203, %193 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %219 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %220 = stablehlo.divide %218#0, %219 : tensor<32768x1024xf32>
    %221 = chlo.erf %220 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %222 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %223 = stablehlo.add %222, %221 : tensor<32768x1024xf32>
    %224 = stablehlo.multiply %223, %218#1 : tensor<32768x1024xf32>
    %225 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %226 = stablehlo.multiply %225, %224 : tensor<32768x1024xf32>
    %227 = stablehlo.multiply %203, %194#2 : tensor<32768x1024xf32>
    %228:2 = stablehlo.optimization_barrier %203, %227 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %229 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %230 = stablehlo.divide %228#0, %229 : tensor<32768x1024xf32>
    %231 = stablehlo.multiply %230, %230 : tensor<32768x1024xf32>
    %232 = stablehlo.negate %231 : tensor<32768x1024xf32>
    %233 = stablehlo.exponential %232 : tensor<32768x1024xf32>
    %234 = stablehlo.multiply %233, %228#1 : tensor<32768x1024xf32>
    %235 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %236 = stablehlo.multiply %235, %234 : tensor<32768x1024xf32>
    %237 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %238 = stablehlo.multiply %237, %236 : tensor<32768x1024xf32>
    %239 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %240 = stablehlo.divide %238, %239 : tensor<32768x1024xf32>
    %241 = stablehlo.add %226, %240 : tensor<32768x1024xf32>
    %242:2 = stablehlo.optimization_barrier %35, %241 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %243 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %244 = stablehlo.divide %242#0, %243 : tensor<32768x1024xf32>
    %245 = chlo.erf %244 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %246 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %247 = stablehlo.add %246, %245 : tensor<32768x1024xf32>
    %248 = stablehlo.multiply %242#0, %247 : tensor<32768x1024xf32>
    %249 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %250 = stablehlo.multiply %249, %248 : tensor<32768x1024xf32>
    %251 = stablehlo.dot_general %242#1, %250, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %252 = stablehlo.transpose %251, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %253 = stablehlo.broadcast_in_dim %252, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %254 = stablehlo.pad %253, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_9 = stablehlo.constant dense<4> : tensor<i32>
    %255 = stablehlo.dynamic_update_slice %89, %254, %c_9, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %256 = stablehlo.dot_general %241, %45, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %257:2 = stablehlo.optimization_barrier %35, %256 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %258 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %259 = stablehlo.divide %257#0, %258 : tensor<32768x1024xf32>
    %260 = chlo.erf %259 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %261 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %262 = stablehlo.add %261, %260 : tensor<32768x1024xf32>
    %263 = stablehlo.multiply %262, %257#1 : tensor<32768x1024xf32>
    %264 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %265 = stablehlo.multiply %264, %263 : tensor<32768x1024xf32>
    %266 = stablehlo.multiply %35, %256 : tensor<32768x1024xf32>
    %267:2 = stablehlo.optimization_barrier %35, %266 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %268 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %269 = stablehlo.divide %267#0, %268 : tensor<32768x1024xf32>
    %270 = stablehlo.multiply %269, %269 : tensor<32768x1024xf32>
    %271 = stablehlo.negate %270 : tensor<32768x1024xf32>
    %272 = stablehlo.exponential %271 : tensor<32768x1024xf32>
    %273 = stablehlo.multiply %272, %267#1 : tensor<32768x1024xf32>
    %274 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %275 = stablehlo.multiply %274, %273 : tensor<32768x1024xf32>
    %276 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %277 = stablehlo.multiply %276, %275 : tensor<32768x1024xf32>
    %278 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %279 = stablehlo.divide %277, %278 : tensor<32768x1024xf32>
    %280 = stablehlo.add %265, %279 : tensor<32768x1024xf32>
    %281 = stablehlo.dot_general %280, %34, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %282:5 = stablehlo.optimization_barrier %arg2, %arg1, %12, %23, %281 : tensor<32768x1024xf32>, tensor<8x1024x1024xf32>, tensor<1024x1024xf32>, tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %283 = stablehlo.slice %282#1 [0:1, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %284 = stablehlo.reshape %283 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %285 = stablehlo.dot_general %282#0, %284, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %286 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %287 = stablehlo.divide %285, %286 : tensor<32768x1024xf32>
    %288 = chlo.erf %287 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %289 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %290 = stablehlo.add %289, %288 : tensor<32768x1024xf32>
    %291 = stablehlo.multiply %285, %290 : tensor<32768x1024xf32>
    %292 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %293 = stablehlo.multiply %292, %291 : tensor<32768x1024xf32>
    %294 = stablehlo.dot_general %293, %282#2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %295 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %296 = stablehlo.divide %294, %295 : tensor<32768x1024xf32>
    %297 = chlo.erf %296 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %298 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %299 = stablehlo.add %298, %297 : tensor<32768x1024xf32>
    %300 = stablehlo.multiply %294, %299 : tensor<32768x1024xf32>
    %301 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %302 = stablehlo.multiply %301, %300 : tensor<32768x1024xf32>
    %303 = stablehlo.dot_general %302, %282#3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %304:2 = stablehlo.optimization_barrier %303, %280 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %305 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %306 = stablehlo.divide %304#0, %305 : tensor<32768x1024xf32>
    %307 = chlo.erf %306 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %308 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %309 = stablehlo.add %308, %307 : tensor<32768x1024xf32>
    %310 = stablehlo.multiply %304#0, %309 : tensor<32768x1024xf32>
    %311 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %312 = stablehlo.multiply %311, %310 : tensor<32768x1024xf32>
    %313 = stablehlo.dot_general %304#1, %312, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %314 = stablehlo.transpose %313, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %315 = stablehlo.broadcast_in_dim %314, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %316 = stablehlo.pad %315, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_10 = stablehlo.constant dense<3> : tensor<i32>
    %317 = stablehlo.dynamic_update_slice %89, %316, %c_10, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %318:2 = stablehlo.optimization_barrier %303, %281 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %319 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %320 = stablehlo.divide %318#0, %319 : tensor<32768x1024xf32>
    %321 = chlo.erf %320 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %322 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %323 = stablehlo.add %322, %321 : tensor<32768x1024xf32>
    %324 = stablehlo.multiply %323, %318#1 : tensor<32768x1024xf32>
    %325 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %326 = stablehlo.multiply %325, %324 : tensor<32768x1024xf32>
    %327 = stablehlo.multiply %303, %282#4 : tensor<32768x1024xf32>
    %328:2 = stablehlo.optimization_barrier %303, %327 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %329 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %330 = stablehlo.divide %328#0, %329 : tensor<32768x1024xf32>
    %331 = stablehlo.multiply %330, %330 : tensor<32768x1024xf32>
    %332 = stablehlo.negate %331 : tensor<32768x1024xf32>
    %333 = stablehlo.exponential %332 : tensor<32768x1024xf32>
    %334 = stablehlo.multiply %333, %328#1 : tensor<32768x1024xf32>
    %335 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %336 = stablehlo.multiply %335, %334 : tensor<32768x1024xf32>
    %337 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %338 = stablehlo.multiply %337, %336 : tensor<32768x1024xf32>
    %339 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %340 = stablehlo.divide %338, %339 : tensor<32768x1024xf32>
    %341 = stablehlo.add %326, %340 : tensor<32768x1024xf32>
    %342:2 = stablehlo.optimization_barrier %294, %341 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %343 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %344 = stablehlo.divide %342#0, %343 : tensor<32768x1024xf32>
    %345 = chlo.erf %344 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %346 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %347 = stablehlo.add %346, %345 : tensor<32768x1024xf32>
    %348 = stablehlo.multiply %342#0, %347 : tensor<32768x1024xf32>
    %349 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %350 = stablehlo.multiply %349, %348 : tensor<32768x1024xf32>
    %351 = stablehlo.dot_general %342#1, %350, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %352 = stablehlo.transpose %351, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %353 = stablehlo.broadcast_in_dim %352, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %354 = stablehlo.pad %353, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_11 = stablehlo.constant dense<2> : tensor<i32>
    %355 = stablehlo.dynamic_update_slice %89, %354, %c_11, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %356 = stablehlo.dot_general %341, %23, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %357:2 = stablehlo.optimization_barrier %294, %356 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %358 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %359 = stablehlo.divide %357#0, %358 : tensor<32768x1024xf32>
    %360 = chlo.erf %359 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %361 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %362 = stablehlo.add %361, %360 : tensor<32768x1024xf32>
    %363 = stablehlo.multiply %362, %357#1 : tensor<32768x1024xf32>
    %364 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %365 = stablehlo.multiply %364, %363 : tensor<32768x1024xf32>
    %366:2 = stablehlo.optimization_barrier %294, %356 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %367 = stablehlo.multiply %366#0, %366#1 : tensor<32768x1024xf32>
    %368:2 = stablehlo.optimization_barrier %294, %367 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %369 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %370 = stablehlo.divide %368#0, %369 : tensor<32768x1024xf32>
    %371 = stablehlo.multiply %370, %370 : tensor<32768x1024xf32>
    %372 = stablehlo.negate %371 : tensor<32768x1024xf32>
    %373 = stablehlo.exponential %372 : tensor<32768x1024xf32>
    %374 = stablehlo.multiply %373, %368#1 : tensor<32768x1024xf32>
    %375 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %376 = stablehlo.multiply %375, %374 : tensor<32768x1024xf32>
    %377 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %378 = stablehlo.multiply %377, %376 : tensor<32768x1024xf32>
    %379 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %380 = stablehlo.divide %378, %379 : tensor<32768x1024xf32>
    %381 = stablehlo.add %365, %380 : tensor<32768x1024xf32>
    %382:2 = stablehlo.optimization_barrier %285, %381 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %383 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %384 = stablehlo.divide %382#0, %383 : tensor<32768x1024xf32>
    %385 = chlo.erf %384 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %386 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %387 = stablehlo.add %386, %385 : tensor<32768x1024xf32>
    %388 = stablehlo.multiply %382#0, %387 : tensor<32768x1024xf32>
    %389 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %390 = stablehlo.multiply %389, %388 : tensor<32768x1024xf32>
    %391 = stablehlo.dot_general %382#1, %390, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %392 = stablehlo.transpose %391, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %393 = stablehlo.broadcast_in_dim %392, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %394 = stablehlo.pad %393, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_12 = stablehlo.constant dense<1> : tensor<i32>
    %395 = stablehlo.dynamic_update_slice %89, %394, %c_12, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %396 = stablehlo.dot_general %381, %12, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %397:2 = stablehlo.optimization_barrier %285, %396 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %398 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %399 = stablehlo.divide %397#0, %398 : tensor<32768x1024xf32>
    %400 = chlo.erf %399 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %401 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %402 = stablehlo.add %401, %400 : tensor<32768x1024xf32>
    %403 = stablehlo.multiply %402, %397#1 : tensor<32768x1024xf32>
    %404 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %405 = stablehlo.multiply %404, %403 : tensor<32768x1024xf32>
    %406:2 = stablehlo.optimization_barrier %285, %396 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %407 = stablehlo.multiply %406#0, %406#1 : tensor<32768x1024xf32>
    %408:2 = stablehlo.optimization_barrier %285, %407 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %409 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %410 = stablehlo.divide %408#0, %409 : tensor<32768x1024xf32>
    %411 = stablehlo.multiply %410, %410 : tensor<32768x1024xf32>
    %412 = stablehlo.negate %411 : tensor<32768x1024xf32>
    %413 = stablehlo.exponential %412 : tensor<32768x1024xf32>
    %414 = stablehlo.multiply %413, %408#1 : tensor<32768x1024xf32>
    %415 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %416 = stablehlo.multiply %415, %414 : tensor<32768x1024xf32>
    %417 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %418 = stablehlo.multiply %417, %416 : tensor<32768x1024xf32>
    %419 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %420 = stablehlo.divide %418, %419 : tensor<32768x1024xf32>
    %421 = stablehlo.add %405, %420 : tensor<32768x1024xf32>
    %422 = stablehlo.dot_general %421, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %423 = stablehlo.transpose %422, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %424 = stablehlo.broadcast_in_dim %423, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %425 = stablehlo.pad %424, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %426 = stablehlo.dynamic_update_slice %89, %425, %c_6, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %427 = stablehlo.add %395, %426 : tensor<8x1024x1024xf32>
    %428 = stablehlo.add %355, %427 : tensor<8x1024x1024xf32>
    %429 = stablehlo.add %317, %428 : tensor<8x1024x1024xf32>
    %430 = stablehlo.add %255, %429 : tensor<8x1024x1024xf32>
    %431 = stablehlo.add %217, %430 : tensor<8x1024x1024xf32>
    %432 = stablehlo.add %167, %431 : tensor<8x1024x1024xf32>
    %433 = stablehlo.add %128, %432 : tensor<8x1024x1024xf32>
    return %88, %433 : tensor<f32>, tensor<8x1024x1024xf32>
  }
}
