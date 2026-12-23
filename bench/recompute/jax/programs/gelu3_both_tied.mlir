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
      %200 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %200 : tensor<f32>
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
    %44 = stablehlo.optimization_barrier %43#1 : tensor<32768x1024xf32>
    %45 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %46 = stablehlo.multiply %45, %44 : tensor<32768x1024xf32>
    %47 = stablehlo.optimization_barrier %46 : tensor<32768x1024xf32>
    %cst_4 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %48 = stablehlo.multiply %24, %41 : tensor<32768x1024xf32>
    %49:2 = stablehlo.optimization_barrier %33, %48 : tensor<f32>, tensor<32768x1024xf32>
    %50 = stablehlo.optimization_barrier %49#1 : tensor<32768x1024xf32>
    %51:2 = stablehlo.optimization_barrier %24, %50 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %52 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %53 = stablehlo.divide %51#0, %52 : tensor<32768x1024xf32>
    %54 = stablehlo.multiply %53, %53 : tensor<32768x1024xf32>
    %55 = stablehlo.negate %54 : tensor<32768x1024xf32>
    %56 = stablehlo.exponential %55 : tensor<32768x1024xf32>
    %57 = stablehlo.multiply %56, %51#1 : tensor<32768x1024xf32>
    %58 = stablehlo.optimization_barrier %57 : tensor<32768x1024xf32>
    %59 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %60 = stablehlo.multiply %59, %58 : tensor<32768x1024xf32>
    %61 = stablehlo.optimization_barrier %60 : tensor<32768x1024xf32>
    %62 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %63 = stablehlo.multiply %62, %61 : tensor<32768x1024xf32>
    %64 = stablehlo.optimization_barrier %63 : tensor<32768x1024xf32>
    %65 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %66 = stablehlo.divide %64, %65 : tensor<32768x1024xf32>
    %67 = stablehlo.optimization_barrier %66 : tensor<32768x1024xf32>
    %68 = stablehlo.add %47, %67 : tensor<32768x1024xf32>
    %69:2 = stablehlo.optimization_barrier %13, %68 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %70 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %71 = stablehlo.divide %69#0, %70 : tensor<32768x1024xf32>
    %72 = chlo.erf %71 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %73 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %74 = stablehlo.add %73, %72 : tensor<32768x1024xf32>
    %75 = stablehlo.multiply %69#0, %74 : tensor<32768x1024xf32>
    %76 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %77 = stablehlo.multiply %76, %75 : tensor<32768x1024xf32>
    %78 = stablehlo.dot_general %69#1, %77, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %79 = stablehlo.optimization_barrier %78 : tensor<1024x1024xf32>
    %80 = stablehlo.transpose %79, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %81 = stablehlo.optimization_barrier %80 : tensor<1024x1024xf32>
    %82 = stablehlo.broadcast_in_dim %81, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %83 = stablehlo.optimization_barrier %82 : tensor<1x1024x1024xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %84 = stablehlo.pad %83, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %85 = stablehlo.optimization_barrier %84 : tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<2> : tensor<i32>
    %c_6 = stablehlo.constant dense<0> : tensor<i32>
    %86 = stablehlo.dynamic_update_slice %34, %85, %c, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %87 = stablehlo.optimization_barrier %86 : tensor<3x1024x1024xf32>
    %88:2 = stablehlo.optimization_barrier %78, %68 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %89:2 = stablehlo.optimization_barrier %arg1, %88#1 : tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %90 = stablehlo.slice %89#0 [2:3, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %91 = stablehlo.reshape %90 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %92 = stablehlo.dot_general %89#1, %91, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %93 = stablehlo.optimization_barrier %92 : tensor<32768x1024xf32>
    %94:2 = stablehlo.optimization_barrier %13, %93 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %95 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %96 = stablehlo.divide %94#0, %95 : tensor<32768x1024xf32>
    %97 = chlo.erf %96 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %98 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %99 = stablehlo.add %98, %97 : tensor<32768x1024xf32>
    %100 = stablehlo.multiply %99, %94#1 : tensor<32768x1024xf32>
    %101 = stablehlo.optimization_barrier %100 : tensor<32768x1024xf32>
    %102 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %103 = stablehlo.multiply %102, %101 : tensor<32768x1024xf32>
    %104 = stablehlo.optimization_barrier %103 : tensor<32768x1024xf32>
    %105 = stablehlo.optimization_barrier %92 : tensor<32768x1024xf32>
    %106 = stablehlo.multiply %13, %105 : tensor<32768x1024xf32>
    %107 = stablehlo.optimization_barrier %106 : tensor<32768x1024xf32>
    %108:2 = stablehlo.optimization_barrier %13, %107 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %109 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %110 = stablehlo.divide %108#0, %109 : tensor<32768x1024xf32>
    %111 = stablehlo.multiply %110, %110 : tensor<32768x1024xf32>
    %112 = stablehlo.negate %111 : tensor<32768x1024xf32>
    %113 = stablehlo.exponential %112 : tensor<32768x1024xf32>
    %114 = stablehlo.multiply %113, %108#1 : tensor<32768x1024xf32>
    %115 = stablehlo.optimization_barrier %114 : tensor<32768x1024xf32>
    %116 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %117 = stablehlo.multiply %116, %115 : tensor<32768x1024xf32>
    %118 = stablehlo.optimization_barrier %117 : tensor<32768x1024xf32>
    %119 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %120 = stablehlo.multiply %119, %118 : tensor<32768x1024xf32>
    %121 = stablehlo.optimization_barrier %120 : tensor<32768x1024xf32>
    %122 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %123 = stablehlo.divide %121, %122 : tensor<32768x1024xf32>
    %124 = stablehlo.optimization_barrier %123 : tensor<32768x1024xf32>
    %125 = stablehlo.add %104, %124 : tensor<32768x1024xf32>
    %126:3 = stablehlo.optimization_barrier %arg2, %arg1, %125 : tensor<32768x1024xf32>, tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %127 = stablehlo.slice %126#1 [0:1, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %128 = stablehlo.reshape %127 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %129 = stablehlo.dot_general %126#0, %128, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %130 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %131 = stablehlo.divide %129, %130 : tensor<32768x1024xf32>
    %132 = chlo.erf %131 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %133 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %134 = stablehlo.add %133, %132 : tensor<32768x1024xf32>
    %135 = stablehlo.multiply %129, %134 : tensor<32768x1024xf32>
    %136 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %137 = stablehlo.multiply %136, %135 : tensor<32768x1024xf32>
    %138 = stablehlo.dot_general %126#2, %137, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %139 = stablehlo.optimization_barrier %138 : tensor<1024x1024xf32>
    %140 = stablehlo.transpose %139, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %141 = stablehlo.optimization_barrier %140 : tensor<1024x1024xf32>
    %142 = stablehlo.broadcast_in_dim %141, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %143 = stablehlo.optimization_barrier %142 : tensor<1x1024x1024xf32>
    %144 = stablehlo.pad %143, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %145 = stablehlo.optimization_barrier %144 : tensor<1x1024x1024xf32>
    %c_7 = stablehlo.constant dense<1> : tensor<i32>
    %146 = stablehlo.dynamic_update_slice %34, %145, %c_7, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %147 = stablehlo.optimization_barrier %146 : tensor<3x1024x1024xf32>
    %148:2 = stablehlo.optimization_barrier %138, %125 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %149:2 = stablehlo.optimization_barrier %arg1, %148#1 : tensor<3x1024x1024xf32>, tensor<32768x1024xf32>
    %150 = stablehlo.slice %149#0 [1:2, 0:1024, 0:1024] : (tensor<3x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %151 = stablehlo.reshape %150 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %152 = stablehlo.dot_general %149#1, %151, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %153 = stablehlo.optimization_barrier %152 : tensor<32768x1024xf32>
    %154:2 = stablehlo.optimization_barrier %129, %153 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %155 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %156 = stablehlo.divide %154#0, %155 : tensor<32768x1024xf32>
    %157 = chlo.erf %156 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %158 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %159 = stablehlo.add %158, %157 : tensor<32768x1024xf32>
    %160 = stablehlo.multiply %159, %154#1 : tensor<32768x1024xf32>
    %161 = stablehlo.optimization_barrier %160 : tensor<32768x1024xf32>
    %162 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %163 = stablehlo.multiply %162, %161 : tensor<32768x1024xf32>
    %164 = stablehlo.optimization_barrier %163 : tensor<32768x1024xf32>
    %165 = stablehlo.optimization_barrier %152 : tensor<32768x1024xf32>
    %166:2 = stablehlo.optimization_barrier %129, %165 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %167 = stablehlo.multiply %166#0, %166#1 : tensor<32768x1024xf32>
    %168 = stablehlo.optimization_barrier %167 : tensor<32768x1024xf32>
    %169:2 = stablehlo.optimization_barrier %129, %168 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %170 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %171 = stablehlo.divide %169#0, %170 : tensor<32768x1024xf32>
    %172 = stablehlo.multiply %171, %171 : tensor<32768x1024xf32>
    %173 = stablehlo.negate %172 : tensor<32768x1024xf32>
    %174 = stablehlo.exponential %173 : tensor<32768x1024xf32>
    %175 = stablehlo.multiply %174, %169#1 : tensor<32768x1024xf32>
    %176 = stablehlo.optimization_barrier %175 : tensor<32768x1024xf32>
    %177 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %178 = stablehlo.multiply %177, %176 : tensor<32768x1024xf32>
    %179 = stablehlo.optimization_barrier %178 : tensor<32768x1024xf32>
    %180 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %181 = stablehlo.multiply %180, %179 : tensor<32768x1024xf32>
    %182 = stablehlo.optimization_barrier %181 : tensor<32768x1024xf32>
    %183 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %184 = stablehlo.divide %182, %183 : tensor<32768x1024xf32>
    %185 = stablehlo.optimization_barrier %184 : tensor<32768x1024xf32>
    %186 = stablehlo.add %164, %185 : tensor<32768x1024xf32>
    %187 = stablehlo.dot_general %186, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %188 = stablehlo.optimization_barrier %187 : tensor<1024x1024xf32>
    %189 = stablehlo.transpose %188, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %190 = stablehlo.optimization_barrier %189 : tensor<1024x1024xf32>
    %191 = stablehlo.broadcast_in_dim %190, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %192 = stablehlo.optimization_barrier %191 : tensor<1x1024x1024xf32>
    %193 = stablehlo.pad %192, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %194 = stablehlo.optimization_barrier %193 : tensor<1x1024x1024xf32>
    %195 = stablehlo.dynamic_update_slice %34, %194, %c_6, %c_6, %c_6 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %196 = stablehlo.optimization_barrier %195 : tensor<3x1024x1024xf32>
    %197 = stablehlo.add %147, %196 : tensor<3x1024x1024xf32>
    %198 = stablehlo.optimization_barrier %197 : tensor<3x1024x1024xf32>
    %199 = stablehlo.add %87, %198 : tensor<3x1024x1024xf32>
    return %33, %199 : tensor<f32>, tensor<3x1024x1024xf32>
  }
}
