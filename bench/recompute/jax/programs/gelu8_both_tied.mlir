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
      %559 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %559 : tensor<f32>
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
    %99 = stablehlo.optimization_barrier %98#1 : tensor<32768x1024xf32>
    %100 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %101 = stablehlo.multiply %100, %99 : tensor<32768x1024xf32>
    %102 = stablehlo.optimization_barrier %101 : tensor<32768x1024xf32>
    %cst_4 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %103 = stablehlo.multiply %79, %96 : tensor<32768x1024xf32>
    %104:2 = stablehlo.optimization_barrier %88, %103 : tensor<f32>, tensor<32768x1024xf32>
    %105 = stablehlo.optimization_barrier %104#1 : tensor<32768x1024xf32>
    %106:2 = stablehlo.optimization_barrier %79, %105 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %107 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %108 = stablehlo.divide %106#0, %107 : tensor<32768x1024xf32>
    %109 = stablehlo.multiply %108, %108 : tensor<32768x1024xf32>
    %110 = stablehlo.negate %109 : tensor<32768x1024xf32>
    %111 = stablehlo.exponential %110 : tensor<32768x1024xf32>
    %112 = stablehlo.multiply %111, %106#1 : tensor<32768x1024xf32>
    %113 = stablehlo.optimization_barrier %112 : tensor<32768x1024xf32>
    %114 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %115 = stablehlo.multiply %114, %113 : tensor<32768x1024xf32>
    %116 = stablehlo.optimization_barrier %115 : tensor<32768x1024xf32>
    %117 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %118 = stablehlo.multiply %117, %116 : tensor<32768x1024xf32>
    %119 = stablehlo.optimization_barrier %118 : tensor<32768x1024xf32>
    %120 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %121 = stablehlo.divide %119, %120 : tensor<32768x1024xf32>
    %122 = stablehlo.optimization_barrier %121 : tensor<32768x1024xf32>
    %123 = stablehlo.add %102, %122 : tensor<32768x1024xf32>
    %124:2 = stablehlo.optimization_barrier %68, %123 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %125 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %126 = stablehlo.divide %124#0, %125 : tensor<32768x1024xf32>
    %127 = chlo.erf %126 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %128 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %129 = stablehlo.add %128, %127 : tensor<32768x1024xf32>
    %130 = stablehlo.multiply %124#0, %129 : tensor<32768x1024xf32>
    %131 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %132 = stablehlo.multiply %131, %130 : tensor<32768x1024xf32>
    %133 = stablehlo.dot_general %124#1, %132, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %134 = stablehlo.optimization_barrier %133 : tensor<1024x1024xf32>
    %135 = stablehlo.transpose %134, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %136 = stablehlo.optimization_barrier %135 : tensor<1024x1024xf32>
    %137 = stablehlo.broadcast_in_dim %136, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %138 = stablehlo.optimization_barrier %137 : tensor<1x1024x1024xf32>
    %cst_5 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %139 = stablehlo.pad %138, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %140 = stablehlo.optimization_barrier %139 : tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<7> : tensor<i32>
    %c_6 = stablehlo.constant dense<0> : tensor<i32>
    %141 = stablehlo.dynamic_update_slice %89, %140, %c, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %142 = stablehlo.optimization_barrier %141 : tensor<8x1024x1024xf32>
    %143:2 = stablehlo.optimization_barrier %133, %123 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %144 = stablehlo.dot_general %143#1, %78, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %145 = stablehlo.optimization_barrier %144 : tensor<32768x1024xf32>
    %146:2 = stablehlo.optimization_barrier %68, %145 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %147 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %148 = stablehlo.divide %146#0, %147 : tensor<32768x1024xf32>
    %149 = chlo.erf %148 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %150 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %151 = stablehlo.add %150, %149 : tensor<32768x1024xf32>
    %152 = stablehlo.multiply %151, %146#1 : tensor<32768x1024xf32>
    %153 = stablehlo.optimization_barrier %152 : tensor<32768x1024xf32>
    %154 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %155 = stablehlo.multiply %154, %153 : tensor<32768x1024xf32>
    %156 = stablehlo.optimization_barrier %155 : tensor<32768x1024xf32>
    %157 = stablehlo.optimization_barrier %144 : tensor<32768x1024xf32>
    %158 = stablehlo.multiply %68, %157 : tensor<32768x1024xf32>
    %159 = stablehlo.optimization_barrier %158 : tensor<32768x1024xf32>
    %160:2 = stablehlo.optimization_barrier %68, %159 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %161 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %162 = stablehlo.divide %160#0, %161 : tensor<32768x1024xf32>
    %163 = stablehlo.multiply %162, %162 : tensor<32768x1024xf32>
    %164 = stablehlo.negate %163 : tensor<32768x1024xf32>
    %165 = stablehlo.exponential %164 : tensor<32768x1024xf32>
    %166 = stablehlo.multiply %165, %160#1 : tensor<32768x1024xf32>
    %167 = stablehlo.optimization_barrier %166 : tensor<32768x1024xf32>
    %168 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %169 = stablehlo.multiply %168, %167 : tensor<32768x1024xf32>
    %170 = stablehlo.optimization_barrier %169 : tensor<32768x1024xf32>
    %171 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %172 = stablehlo.multiply %171, %170 : tensor<32768x1024xf32>
    %173 = stablehlo.optimization_barrier %172 : tensor<32768x1024xf32>
    %174 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %175 = stablehlo.divide %173, %174 : tensor<32768x1024xf32>
    %176 = stablehlo.optimization_barrier %175 : tensor<32768x1024xf32>
    %177 = stablehlo.add %156, %176 : tensor<32768x1024xf32>
    %178:2 = stablehlo.optimization_barrier %57, %177 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %179 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %180 = stablehlo.divide %178#0, %179 : tensor<32768x1024xf32>
    %181 = chlo.erf %180 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %182 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %183 = stablehlo.add %182, %181 : tensor<32768x1024xf32>
    %184 = stablehlo.multiply %178#0, %183 : tensor<32768x1024xf32>
    %185 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %186 = stablehlo.multiply %185, %184 : tensor<32768x1024xf32>
    %187 = stablehlo.dot_general %178#1, %186, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %188 = stablehlo.optimization_barrier %187 : tensor<1024x1024xf32>
    %189 = stablehlo.transpose %188, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %190 = stablehlo.optimization_barrier %189 : tensor<1024x1024xf32>
    %191 = stablehlo.broadcast_in_dim %190, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %192 = stablehlo.optimization_barrier %191 : tensor<1x1024x1024xf32>
    %193 = stablehlo.pad %192, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %194 = stablehlo.optimization_barrier %193 : tensor<1x1024x1024xf32>
    %c_7 = stablehlo.constant dense<6> : tensor<i32>
    %195 = stablehlo.dynamic_update_slice %89, %194, %c_7, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %196 = stablehlo.optimization_barrier %195 : tensor<8x1024x1024xf32>
    %197:2 = stablehlo.optimization_barrier %187, %177 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %198 = stablehlo.dot_general %197#1, %67, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %199 = stablehlo.optimization_barrier %198 : tensor<32768x1024xf32>
    %200:2 = stablehlo.optimization_barrier %57, %199 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %201 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %202 = stablehlo.divide %200#0, %201 : tensor<32768x1024xf32>
    %203 = chlo.erf %202 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %204 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %205 = stablehlo.add %204, %203 : tensor<32768x1024xf32>
    %206 = stablehlo.multiply %205, %200#1 : tensor<32768x1024xf32>
    %207 = stablehlo.optimization_barrier %206 : tensor<32768x1024xf32>
    %208 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %209 = stablehlo.multiply %208, %207 : tensor<32768x1024xf32>
    %210 = stablehlo.optimization_barrier %209 : tensor<32768x1024xf32>
    %211 = stablehlo.optimization_barrier %198 : tensor<32768x1024xf32>
    %212 = stablehlo.multiply %57, %211 : tensor<32768x1024xf32>
    %213 = stablehlo.optimization_barrier %212 : tensor<32768x1024xf32>
    %214:2 = stablehlo.optimization_barrier %57, %213 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %215 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %216 = stablehlo.divide %214#0, %215 : tensor<32768x1024xf32>
    %217 = stablehlo.multiply %216, %216 : tensor<32768x1024xf32>
    %218 = stablehlo.negate %217 : tensor<32768x1024xf32>
    %219 = stablehlo.exponential %218 : tensor<32768x1024xf32>
    %220 = stablehlo.multiply %219, %214#1 : tensor<32768x1024xf32>
    %221 = stablehlo.optimization_barrier %220 : tensor<32768x1024xf32>
    %222 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %223 = stablehlo.multiply %222, %221 : tensor<32768x1024xf32>
    %224 = stablehlo.optimization_barrier %223 : tensor<32768x1024xf32>
    %225 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %226 = stablehlo.multiply %225, %224 : tensor<32768x1024xf32>
    %227 = stablehlo.optimization_barrier %226 : tensor<32768x1024xf32>
    %228 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %229 = stablehlo.divide %227, %228 : tensor<32768x1024xf32>
    %230 = stablehlo.optimization_barrier %229 : tensor<32768x1024xf32>
    %231 = stablehlo.add %210, %230 : tensor<32768x1024xf32>
    %232:3 = stablehlo.optimization_barrier %35, %45, %231 : tensor<32768x1024xf32>, tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %233 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %234 = stablehlo.divide %232#0, %233 : tensor<32768x1024xf32>
    %235 = chlo.erf %234 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %236 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %237 = stablehlo.add %236, %235 : tensor<32768x1024xf32>
    %238 = stablehlo.multiply %232#0, %237 : tensor<32768x1024xf32>
    %239 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %240 = stablehlo.multiply %239, %238 : tensor<32768x1024xf32>
    %241 = stablehlo.dot_general %240, %232#1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %242 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %243 = stablehlo.divide %241, %242 : tensor<32768x1024xf32>
    %244 = chlo.erf %243 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %245 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %246 = stablehlo.add %245, %244 : tensor<32768x1024xf32>
    %247 = stablehlo.multiply %241, %246 : tensor<32768x1024xf32>
    %248 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %249 = stablehlo.multiply %248, %247 : tensor<32768x1024xf32>
    %250 = stablehlo.dot_general %232#2, %249, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %251 = stablehlo.optimization_barrier %250 : tensor<1024x1024xf32>
    %252 = stablehlo.transpose %251, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %253 = stablehlo.optimization_barrier %252 : tensor<1024x1024xf32>
    %254 = stablehlo.broadcast_in_dim %253, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %255 = stablehlo.optimization_barrier %254 : tensor<1x1024x1024xf32>
    %256 = stablehlo.pad %255, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %257 = stablehlo.optimization_barrier %256 : tensor<1x1024x1024xf32>
    %c_8 = stablehlo.constant dense<5> : tensor<i32>
    %258 = stablehlo.dynamic_update_slice %89, %257, %c_8, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %259 = stablehlo.optimization_barrier %258 : tensor<8x1024x1024xf32>
    %260:2 = stablehlo.optimization_barrier %250, %231 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %261 = stablehlo.dot_general %260#1, %56, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %262 = stablehlo.optimization_barrier %261 : tensor<32768x1024xf32>
    %263:2 = stablehlo.optimization_barrier %241, %262 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %264 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %265 = stablehlo.divide %263#0, %264 : tensor<32768x1024xf32>
    %266 = chlo.erf %265 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %267 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %268 = stablehlo.add %267, %266 : tensor<32768x1024xf32>
    %269 = stablehlo.multiply %268, %263#1 : tensor<32768x1024xf32>
    %270 = stablehlo.optimization_barrier %269 : tensor<32768x1024xf32>
    %271 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %272 = stablehlo.multiply %271, %270 : tensor<32768x1024xf32>
    %273 = stablehlo.optimization_barrier %272 : tensor<32768x1024xf32>
    %274 = stablehlo.optimization_barrier %261 : tensor<32768x1024xf32>
    %275:2 = stablehlo.optimization_barrier %241, %274 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %276 = stablehlo.multiply %275#0, %275#1 : tensor<32768x1024xf32>
    %277 = stablehlo.optimization_barrier %276 : tensor<32768x1024xf32>
    %278:2 = stablehlo.optimization_barrier %241, %277 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %279 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %280 = stablehlo.divide %278#0, %279 : tensor<32768x1024xf32>
    %281 = stablehlo.multiply %280, %280 : tensor<32768x1024xf32>
    %282 = stablehlo.negate %281 : tensor<32768x1024xf32>
    %283 = stablehlo.exponential %282 : tensor<32768x1024xf32>
    %284 = stablehlo.multiply %283, %278#1 : tensor<32768x1024xf32>
    %285 = stablehlo.optimization_barrier %284 : tensor<32768x1024xf32>
    %286 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %287 = stablehlo.multiply %286, %285 : tensor<32768x1024xf32>
    %288 = stablehlo.optimization_barrier %287 : tensor<32768x1024xf32>
    %289 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %290 = stablehlo.multiply %289, %288 : tensor<32768x1024xf32>
    %291 = stablehlo.optimization_barrier %290 : tensor<32768x1024xf32>
    %292 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %293 = stablehlo.divide %291, %292 : tensor<32768x1024xf32>
    %294 = stablehlo.optimization_barrier %293 : tensor<32768x1024xf32>
    %295 = stablehlo.add %273, %294 : tensor<32768x1024xf32>
    %296:2 = stablehlo.optimization_barrier %35, %295 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %297 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %298 = stablehlo.divide %296#0, %297 : tensor<32768x1024xf32>
    %299 = chlo.erf %298 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %300 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %301 = stablehlo.add %300, %299 : tensor<32768x1024xf32>
    %302 = stablehlo.multiply %296#0, %301 : tensor<32768x1024xf32>
    %303 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %304 = stablehlo.multiply %303, %302 : tensor<32768x1024xf32>
    %305 = stablehlo.dot_general %296#1, %304, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %306 = stablehlo.optimization_barrier %305 : tensor<1024x1024xf32>
    %307 = stablehlo.transpose %306, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %308 = stablehlo.optimization_barrier %307 : tensor<1024x1024xf32>
    %309 = stablehlo.broadcast_in_dim %308, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %310 = stablehlo.optimization_barrier %309 : tensor<1x1024x1024xf32>
    %311 = stablehlo.pad %310, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %312 = stablehlo.optimization_barrier %311 : tensor<1x1024x1024xf32>
    %c_9 = stablehlo.constant dense<4> : tensor<i32>
    %313 = stablehlo.dynamic_update_slice %89, %312, %c_9, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %314 = stablehlo.optimization_barrier %313 : tensor<8x1024x1024xf32>
    %315:2 = stablehlo.optimization_barrier %305, %295 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %316 = stablehlo.dot_general %315#1, %45, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %317 = stablehlo.optimization_barrier %316 : tensor<32768x1024xf32>
    %318:2 = stablehlo.optimization_barrier %35, %317 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %319 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %320 = stablehlo.divide %318#0, %319 : tensor<32768x1024xf32>
    %321 = chlo.erf %320 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %322 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %323 = stablehlo.add %322, %321 : tensor<32768x1024xf32>
    %324 = stablehlo.multiply %323, %318#1 : tensor<32768x1024xf32>
    %325 = stablehlo.optimization_barrier %324 : tensor<32768x1024xf32>
    %326 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %327 = stablehlo.multiply %326, %325 : tensor<32768x1024xf32>
    %328 = stablehlo.optimization_barrier %327 : tensor<32768x1024xf32>
    %329 = stablehlo.optimization_barrier %316 : tensor<32768x1024xf32>
    %330 = stablehlo.multiply %35, %329 : tensor<32768x1024xf32>
    %331 = stablehlo.optimization_barrier %330 : tensor<32768x1024xf32>
    %332:2 = stablehlo.optimization_barrier %35, %331 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %333 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %334 = stablehlo.divide %332#0, %333 : tensor<32768x1024xf32>
    %335 = stablehlo.multiply %334, %334 : tensor<32768x1024xf32>
    %336 = stablehlo.negate %335 : tensor<32768x1024xf32>
    %337 = stablehlo.exponential %336 : tensor<32768x1024xf32>
    %338 = stablehlo.multiply %337, %332#1 : tensor<32768x1024xf32>
    %339 = stablehlo.optimization_barrier %338 : tensor<32768x1024xf32>
    %340 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %341 = stablehlo.multiply %340, %339 : tensor<32768x1024xf32>
    %342 = stablehlo.optimization_barrier %341 : tensor<32768x1024xf32>
    %343 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %344 = stablehlo.multiply %343, %342 : tensor<32768x1024xf32>
    %345 = stablehlo.optimization_barrier %344 : tensor<32768x1024xf32>
    %346 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %347 = stablehlo.divide %345, %346 : tensor<32768x1024xf32>
    %348 = stablehlo.optimization_barrier %347 : tensor<32768x1024xf32>
    %349 = stablehlo.add %328, %348 : tensor<32768x1024xf32>
    %350:5 = stablehlo.optimization_barrier %arg2, %arg1, %12, %23, %349 : tensor<32768x1024xf32>, tensor<8x1024x1024xf32>, tensor<1024x1024xf32>, tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %351 = stablehlo.slice %350#1 [0:1, 0:1024, 0:1024] : (tensor<8x1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %352 = stablehlo.reshape %351 : (tensor<1x1024x1024xf32>) -> tensor<1024x1024xf32>
    %353 = stablehlo.dot_general %350#0, %352, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %354 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %355 = stablehlo.divide %353, %354 : tensor<32768x1024xf32>
    %356 = chlo.erf %355 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %357 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %358 = stablehlo.add %357, %356 : tensor<32768x1024xf32>
    %359 = stablehlo.multiply %353, %358 : tensor<32768x1024xf32>
    %360 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %361 = stablehlo.multiply %360, %359 : tensor<32768x1024xf32>
    %362 = stablehlo.dot_general %361, %350#2, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %363 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %364 = stablehlo.divide %362, %363 : tensor<32768x1024xf32>
    %365 = chlo.erf %364 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %366 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %367 = stablehlo.add %366, %365 : tensor<32768x1024xf32>
    %368 = stablehlo.multiply %362, %367 : tensor<32768x1024xf32>
    %369 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %370 = stablehlo.multiply %369, %368 : tensor<32768x1024xf32>
    %371 = stablehlo.dot_general %370, %350#3, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %372 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %373 = stablehlo.divide %371, %372 : tensor<32768x1024xf32>
    %374 = chlo.erf %373 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %375 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %376 = stablehlo.add %375, %374 : tensor<32768x1024xf32>
    %377 = stablehlo.multiply %371, %376 : tensor<32768x1024xf32>
    %378 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %379 = stablehlo.multiply %378, %377 : tensor<32768x1024xf32>
    %380 = stablehlo.dot_general %350#4, %379, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %381 = stablehlo.optimization_barrier %380 : tensor<1024x1024xf32>
    %382 = stablehlo.transpose %381, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %383 = stablehlo.optimization_barrier %382 : tensor<1024x1024xf32>
    %384 = stablehlo.broadcast_in_dim %383, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %385 = stablehlo.optimization_barrier %384 : tensor<1x1024x1024xf32>
    %386 = stablehlo.pad %385, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %387 = stablehlo.optimization_barrier %386 : tensor<1x1024x1024xf32>
    %c_10 = stablehlo.constant dense<3> : tensor<i32>
    %388 = stablehlo.dynamic_update_slice %89, %387, %c_10, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %389 = stablehlo.optimization_barrier %388 : tensor<8x1024x1024xf32>
    %390:2 = stablehlo.optimization_barrier %380, %349 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %391 = stablehlo.dot_general %390#1, %34, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %392 = stablehlo.optimization_barrier %391 : tensor<32768x1024xf32>
    %393:2 = stablehlo.optimization_barrier %371, %392 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %394 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %395 = stablehlo.divide %393#0, %394 : tensor<32768x1024xf32>
    %396 = chlo.erf %395 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %397 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %398 = stablehlo.add %397, %396 : tensor<32768x1024xf32>
    %399 = stablehlo.multiply %398, %393#1 : tensor<32768x1024xf32>
    %400 = stablehlo.optimization_barrier %399 : tensor<32768x1024xf32>
    %401 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %402 = stablehlo.multiply %401, %400 : tensor<32768x1024xf32>
    %403 = stablehlo.optimization_barrier %402 : tensor<32768x1024xf32>
    %404 = stablehlo.optimization_barrier %391 : tensor<32768x1024xf32>
    %405:2 = stablehlo.optimization_barrier %371, %404 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %406 = stablehlo.multiply %405#0, %405#1 : tensor<32768x1024xf32>
    %407 = stablehlo.optimization_barrier %406 : tensor<32768x1024xf32>
    %408:2 = stablehlo.optimization_barrier %371, %407 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %409 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %410 = stablehlo.divide %408#0, %409 : tensor<32768x1024xf32>
    %411 = stablehlo.multiply %410, %410 : tensor<32768x1024xf32>
    %412 = stablehlo.negate %411 : tensor<32768x1024xf32>
    %413 = stablehlo.exponential %412 : tensor<32768x1024xf32>
    %414 = stablehlo.multiply %413, %408#1 : tensor<32768x1024xf32>
    %415 = stablehlo.optimization_barrier %414 : tensor<32768x1024xf32>
    %416 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %417 = stablehlo.multiply %416, %415 : tensor<32768x1024xf32>
    %418 = stablehlo.optimization_barrier %417 : tensor<32768x1024xf32>
    %419 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %420 = stablehlo.multiply %419, %418 : tensor<32768x1024xf32>
    %421 = stablehlo.optimization_barrier %420 : tensor<32768x1024xf32>
    %422 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %423 = stablehlo.divide %421, %422 : tensor<32768x1024xf32>
    %424 = stablehlo.optimization_barrier %423 : tensor<32768x1024xf32>
    %425 = stablehlo.add %403, %424 : tensor<32768x1024xf32>
    %426:2 = stablehlo.optimization_barrier %362, %425 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %427 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %428 = stablehlo.divide %426#0, %427 : tensor<32768x1024xf32>
    %429 = chlo.erf %428 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %430 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %431 = stablehlo.add %430, %429 : tensor<32768x1024xf32>
    %432 = stablehlo.multiply %426#0, %431 : tensor<32768x1024xf32>
    %433 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %434 = stablehlo.multiply %433, %432 : tensor<32768x1024xf32>
    %435 = stablehlo.dot_general %426#1, %434, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %436 = stablehlo.optimization_barrier %435 : tensor<1024x1024xf32>
    %437 = stablehlo.transpose %436, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %438 = stablehlo.optimization_barrier %437 : tensor<1024x1024xf32>
    %439 = stablehlo.broadcast_in_dim %438, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %440 = stablehlo.optimization_barrier %439 : tensor<1x1024x1024xf32>
    %441 = stablehlo.pad %440, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %442 = stablehlo.optimization_barrier %441 : tensor<1x1024x1024xf32>
    %c_11 = stablehlo.constant dense<2> : tensor<i32>
    %443 = stablehlo.dynamic_update_slice %89, %442, %c_11, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %444 = stablehlo.optimization_barrier %443 : tensor<8x1024x1024xf32>
    %445:2 = stablehlo.optimization_barrier %435, %425 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %446 = stablehlo.dot_general %445#1, %23, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %447 = stablehlo.optimization_barrier %446 : tensor<32768x1024xf32>
    %448:2 = stablehlo.optimization_barrier %362, %447 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %449 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %450 = stablehlo.divide %448#0, %449 : tensor<32768x1024xf32>
    %451 = chlo.erf %450 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %452 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %453 = stablehlo.add %452, %451 : tensor<32768x1024xf32>
    %454 = stablehlo.multiply %453, %448#1 : tensor<32768x1024xf32>
    %455 = stablehlo.optimization_barrier %454 : tensor<32768x1024xf32>
    %456 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %457 = stablehlo.multiply %456, %455 : tensor<32768x1024xf32>
    %458 = stablehlo.optimization_barrier %457 : tensor<32768x1024xf32>
    %459 = stablehlo.optimization_barrier %446 : tensor<32768x1024xf32>
    %460:2 = stablehlo.optimization_barrier %362, %459 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %461 = stablehlo.multiply %460#0, %460#1 : tensor<32768x1024xf32>
    %462 = stablehlo.optimization_barrier %461 : tensor<32768x1024xf32>
    %463:2 = stablehlo.optimization_barrier %362, %462 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %464 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %465 = stablehlo.divide %463#0, %464 : tensor<32768x1024xf32>
    %466 = stablehlo.multiply %465, %465 : tensor<32768x1024xf32>
    %467 = stablehlo.negate %466 : tensor<32768x1024xf32>
    %468 = stablehlo.exponential %467 : tensor<32768x1024xf32>
    %469 = stablehlo.multiply %468, %463#1 : tensor<32768x1024xf32>
    %470 = stablehlo.optimization_barrier %469 : tensor<32768x1024xf32>
    %471 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %472 = stablehlo.multiply %471, %470 : tensor<32768x1024xf32>
    %473 = stablehlo.optimization_barrier %472 : tensor<32768x1024xf32>
    %474 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %475 = stablehlo.multiply %474, %473 : tensor<32768x1024xf32>
    %476 = stablehlo.optimization_barrier %475 : tensor<32768x1024xf32>
    %477 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %478 = stablehlo.divide %476, %477 : tensor<32768x1024xf32>
    %479 = stablehlo.optimization_barrier %478 : tensor<32768x1024xf32>
    %480 = stablehlo.add %458, %479 : tensor<32768x1024xf32>
    %481:2 = stablehlo.optimization_barrier %353, %480 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %482 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %483 = stablehlo.divide %481#0, %482 : tensor<32768x1024xf32>
    %484 = chlo.erf %483 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %485 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %486 = stablehlo.add %485, %484 : tensor<32768x1024xf32>
    %487 = stablehlo.multiply %481#0, %486 : tensor<32768x1024xf32>
    %488 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %489 = stablehlo.multiply %488, %487 : tensor<32768x1024xf32>
    %490 = stablehlo.dot_general %481#1, %489, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %491 = stablehlo.optimization_barrier %490 : tensor<1024x1024xf32>
    %492 = stablehlo.transpose %491, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %493 = stablehlo.optimization_barrier %492 : tensor<1024x1024xf32>
    %494 = stablehlo.broadcast_in_dim %493, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %495 = stablehlo.optimization_barrier %494 : tensor<1x1024x1024xf32>
    %496 = stablehlo.pad %495, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %497 = stablehlo.optimization_barrier %496 : tensor<1x1024x1024xf32>
    %c_12 = stablehlo.constant dense<1> : tensor<i32>
    %498 = stablehlo.dynamic_update_slice %89, %497, %c_12, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %499 = stablehlo.optimization_barrier %498 : tensor<8x1024x1024xf32>
    %500:2 = stablehlo.optimization_barrier %490, %480 : tensor<1024x1024xf32>, tensor<32768x1024xf32>
    %501 = stablehlo.dot_general %500#1, %12, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %502 = stablehlo.optimization_barrier %501 : tensor<32768x1024xf32>
    %503:2 = stablehlo.optimization_barrier %353, %502 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %504 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %505 = stablehlo.divide %503#0, %504 : tensor<32768x1024xf32>
    %506 = chlo.erf %505 : tensor<32768x1024xf32> -> tensor<32768x1024xf32>
    %507 = stablehlo.broadcast_in_dim %cst_0, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %508 = stablehlo.add %507, %506 : tensor<32768x1024xf32>
    %509 = stablehlo.multiply %508, %503#1 : tensor<32768x1024xf32>
    %510 = stablehlo.optimization_barrier %509 : tensor<32768x1024xf32>
    %511 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %512 = stablehlo.multiply %511, %510 : tensor<32768x1024xf32>
    %513 = stablehlo.optimization_barrier %512 : tensor<32768x1024xf32>
    %514 = stablehlo.optimization_barrier %501 : tensor<32768x1024xf32>
    %515:2 = stablehlo.optimization_barrier %353, %514 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %516 = stablehlo.multiply %515#0, %515#1 : tensor<32768x1024xf32>
    %517 = stablehlo.optimization_barrier %516 : tensor<32768x1024xf32>
    %518:2 = stablehlo.optimization_barrier %353, %517 : tensor<32768x1024xf32>, tensor<32768x1024xf32>
    %519 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %520 = stablehlo.divide %518#0, %519 : tensor<32768x1024xf32>
    %521 = stablehlo.multiply %520, %520 : tensor<32768x1024xf32>
    %522 = stablehlo.negate %521 : tensor<32768x1024xf32>
    %523 = stablehlo.exponential %522 : tensor<32768x1024xf32>
    %524 = stablehlo.multiply %523, %518#1 : tensor<32768x1024xf32>
    %525 = stablehlo.optimization_barrier %524 : tensor<32768x1024xf32>
    %526 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %527 = stablehlo.multiply %526, %525 : tensor<32768x1024xf32>
    %528 = stablehlo.optimization_barrier %527 : tensor<32768x1024xf32>
    %529 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %530 = stablehlo.multiply %529, %528 : tensor<32768x1024xf32>
    %531 = stablehlo.optimization_barrier %530 : tensor<32768x1024xf32>
    %532 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %533 = stablehlo.divide %531, %532 : tensor<32768x1024xf32>
    %534 = stablehlo.optimization_barrier %533 : tensor<32768x1024xf32>
    %535 = stablehlo.add %513, %534 : tensor<32768x1024xf32>
    %536 = stablehlo.dot_general %535, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %537 = stablehlo.optimization_barrier %536 : tensor<1024x1024xf32>
    %538 = stablehlo.transpose %537, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %539 = stablehlo.optimization_barrier %538 : tensor<1024x1024xf32>
    %540 = stablehlo.broadcast_in_dim %539, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %541 = stablehlo.optimization_barrier %540 : tensor<1x1024x1024xf32>
    %542 = stablehlo.pad %541, %cst_5, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %543 = stablehlo.optimization_barrier %542 : tensor<1x1024x1024xf32>
    %544 = stablehlo.dynamic_update_slice %89, %543, %c_6, %c_6, %c_6 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %545 = stablehlo.optimization_barrier %544 : tensor<8x1024x1024xf32>
    %546 = stablehlo.add %499, %545 : tensor<8x1024x1024xf32>
    %547 = stablehlo.optimization_barrier %546 : tensor<8x1024x1024xf32>
    %548 = stablehlo.add %444, %547 : tensor<8x1024x1024xf32>
    %549 = stablehlo.optimization_barrier %548 : tensor<8x1024x1024xf32>
    %550 = stablehlo.add %389, %549 : tensor<8x1024x1024xf32>
    %551 = stablehlo.optimization_barrier %550 : tensor<8x1024x1024xf32>
    %552 = stablehlo.add %314, %551 : tensor<8x1024x1024xf32>
    %553 = stablehlo.optimization_barrier %552 : tensor<8x1024x1024xf32>
    %554 = stablehlo.add %259, %553 : tensor<8x1024x1024xf32>
    %555 = stablehlo.optimization_barrier %554 : tensor<8x1024x1024xf32>
    %556 = stablehlo.add %196, %555 : tensor<8x1024x1024xf32>
    %557 = stablehlo.optimization_barrier %556 : tensor<8x1024x1024xf32>
    %558 = stablehlo.add %142, %557 : tensor<8x1024x1024xf32>
    return %88, %558 : tensor<f32>, tensor<8x1024x1024xf32>
  }
}
