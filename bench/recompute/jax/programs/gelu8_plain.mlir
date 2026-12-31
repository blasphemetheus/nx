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
      %262 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %262 : tensor<f32>
    }
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %89 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<8x1024x1024xf32>
    %cst_4 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %90 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %91 = stablehlo.multiply %90, %84 : tensor<32768x1024xf32>
    %cst_5 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %92 = stablehlo.multiply %81, %81 : tensor<32768x1024xf32>
    %93 = stablehlo.negate %92 : tensor<32768x1024xf32>
    %94 = stablehlo.exponential %93 : tensor<32768x1024xf32>
    %95 = stablehlo.multiply %94, %79 : tensor<32768x1024xf32>
    %96 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %97 = stablehlo.multiply %96, %95 : tensor<32768x1024xf32>
    %98 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %99 = stablehlo.multiply %98, %97 : tensor<32768x1024xf32>
    %100 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %101 = stablehlo.divide %99, %100 : tensor<32768x1024xf32>
    %102 = stablehlo.add %91, %101 : tensor<32768x1024xf32>
    %103 = stablehlo.dot_general %102, %76, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %104 = stablehlo.transpose %103, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %105 = stablehlo.broadcast_in_dim %104, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %cst_6 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %106 = stablehlo.pad %105, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<7> : tensor<i32>
    %c_7 = stablehlo.constant dense<0> : tensor<i32>
    %107 = stablehlo.dynamic_update_slice %89, %106, %c, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %108 = stablehlo.dot_general %102, %78, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %109 = stablehlo.multiply %73, %108 : tensor<32768x1024xf32>
    %110 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %111 = stablehlo.multiply %110, %109 : tensor<32768x1024xf32>
    %112 = stablehlo.multiply %70, %70 : tensor<32768x1024xf32>
    %113 = stablehlo.negate %112 : tensor<32768x1024xf32>
    %114 = stablehlo.exponential %113 : tensor<32768x1024xf32>
    %115 = stablehlo.multiply %68, %108 : tensor<32768x1024xf32>
    %116 = stablehlo.multiply %114, %115 : tensor<32768x1024xf32>
    %117 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %118 = stablehlo.multiply %117, %116 : tensor<32768x1024xf32>
    %119 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %120 = stablehlo.multiply %119, %118 : tensor<32768x1024xf32>
    %121 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %122 = stablehlo.divide %120, %121 : tensor<32768x1024xf32>
    %123 = stablehlo.add %111, %122 : tensor<32768x1024xf32>
    %124 = stablehlo.dot_general %123, %65, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %125 = stablehlo.transpose %124, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %126 = stablehlo.broadcast_in_dim %125, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %127 = stablehlo.pad %126, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_8 = stablehlo.constant dense<6> : tensor<i32>
    %128 = stablehlo.dynamic_update_slice %89, %127, %c_8, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %129 = stablehlo.dot_general %123, %67, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %130 = stablehlo.multiply %62, %129 : tensor<32768x1024xf32>
    %131 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %132 = stablehlo.multiply %131, %130 : tensor<32768x1024xf32>
    %133 = stablehlo.multiply %59, %59 : tensor<32768x1024xf32>
    %134 = stablehlo.negate %133 : tensor<32768x1024xf32>
    %135 = stablehlo.exponential %134 : tensor<32768x1024xf32>
    %136 = stablehlo.multiply %57, %129 : tensor<32768x1024xf32>
    %137 = stablehlo.multiply %135, %136 : tensor<32768x1024xf32>
    %138 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %139 = stablehlo.multiply %138, %137 : tensor<32768x1024xf32>
    %140 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %141 = stablehlo.multiply %140, %139 : tensor<32768x1024xf32>
    %142 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %143 = stablehlo.divide %141, %142 : tensor<32768x1024xf32>
    %144 = stablehlo.add %132, %143 : tensor<32768x1024xf32>
    %145 = stablehlo.dot_general %144, %54, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %146 = stablehlo.transpose %145, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %147 = stablehlo.broadcast_in_dim %146, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %148 = stablehlo.pad %147, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_9 = stablehlo.constant dense<5> : tensor<i32>
    %149 = stablehlo.dynamic_update_slice %89, %148, %c_9, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %150 = stablehlo.dot_general %144, %56, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %151 = stablehlo.multiply %51, %150 : tensor<32768x1024xf32>
    %152 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %153 = stablehlo.multiply %152, %151 : tensor<32768x1024xf32>
    %154 = stablehlo.multiply %48, %48 : tensor<32768x1024xf32>
    %155 = stablehlo.negate %154 : tensor<32768x1024xf32>
    %156 = stablehlo.exponential %155 : tensor<32768x1024xf32>
    %157 = stablehlo.multiply %46, %150 : tensor<32768x1024xf32>
    %158 = stablehlo.multiply %156, %157 : tensor<32768x1024xf32>
    %159 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %160 = stablehlo.multiply %159, %158 : tensor<32768x1024xf32>
    %161 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %162 = stablehlo.multiply %161, %160 : tensor<32768x1024xf32>
    %163 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %164 = stablehlo.divide %162, %163 : tensor<32768x1024xf32>
    %165 = stablehlo.add %153, %164 : tensor<32768x1024xf32>
    %166 = stablehlo.dot_general %165, %43, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %167 = stablehlo.transpose %166, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %168 = stablehlo.broadcast_in_dim %167, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %169 = stablehlo.pad %168, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_10 = stablehlo.constant dense<4> : tensor<i32>
    %170 = stablehlo.dynamic_update_slice %89, %169, %c_10, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %171 = stablehlo.dot_general %165, %45, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %172 = stablehlo.multiply %40, %171 : tensor<32768x1024xf32>
    %173 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %174 = stablehlo.multiply %173, %172 : tensor<32768x1024xf32>
    %175 = stablehlo.multiply %37, %37 : tensor<32768x1024xf32>
    %176 = stablehlo.negate %175 : tensor<32768x1024xf32>
    %177 = stablehlo.exponential %176 : tensor<32768x1024xf32>
    %178 = stablehlo.multiply %35, %171 : tensor<32768x1024xf32>
    %179 = stablehlo.multiply %177, %178 : tensor<32768x1024xf32>
    %180 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %181 = stablehlo.multiply %180, %179 : tensor<32768x1024xf32>
    %182 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %183 = stablehlo.multiply %182, %181 : tensor<32768x1024xf32>
    %184 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %185 = stablehlo.divide %183, %184 : tensor<32768x1024xf32>
    %186 = stablehlo.add %174, %185 : tensor<32768x1024xf32>
    %187 = stablehlo.dot_general %186, %32, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %188 = stablehlo.transpose %187, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %189 = stablehlo.broadcast_in_dim %188, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %190 = stablehlo.pad %189, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_11 = stablehlo.constant dense<3> : tensor<i32>
    %191 = stablehlo.dynamic_update_slice %89, %190, %c_11, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %192 = stablehlo.dot_general %186, %34, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %193 = stablehlo.multiply %29, %192 : tensor<32768x1024xf32>
    %194 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %195 = stablehlo.multiply %194, %193 : tensor<32768x1024xf32>
    %196 = stablehlo.multiply %26, %26 : tensor<32768x1024xf32>
    %197 = stablehlo.negate %196 : tensor<32768x1024xf32>
    %198 = stablehlo.exponential %197 : tensor<32768x1024xf32>
    %199 = stablehlo.multiply %24, %192 : tensor<32768x1024xf32>
    %200 = stablehlo.multiply %198, %199 : tensor<32768x1024xf32>
    %201 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %202 = stablehlo.multiply %201, %200 : tensor<32768x1024xf32>
    %203 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %204 = stablehlo.multiply %203, %202 : tensor<32768x1024xf32>
    %205 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %206 = stablehlo.divide %204, %205 : tensor<32768x1024xf32>
    %207 = stablehlo.add %195, %206 : tensor<32768x1024xf32>
    %208 = stablehlo.dot_general %207, %21, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %209 = stablehlo.transpose %208, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %210 = stablehlo.broadcast_in_dim %209, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %211 = stablehlo.pad %210, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_12 = stablehlo.constant dense<2> : tensor<i32>
    %212 = stablehlo.dynamic_update_slice %89, %211, %c_12, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %213 = stablehlo.dot_general %207, %23, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %214 = stablehlo.multiply %18, %213 : tensor<32768x1024xf32>
    %215 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %216 = stablehlo.multiply %215, %214 : tensor<32768x1024xf32>
    %217 = stablehlo.multiply %15, %15 : tensor<32768x1024xf32>
    %218 = stablehlo.negate %217 : tensor<32768x1024xf32>
    %219 = stablehlo.exponential %218 : tensor<32768x1024xf32>
    %220 = stablehlo.multiply %13, %213 : tensor<32768x1024xf32>
    %221 = stablehlo.multiply %219, %220 : tensor<32768x1024xf32>
    %222 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %223 = stablehlo.multiply %222, %221 : tensor<32768x1024xf32>
    %224 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %225 = stablehlo.multiply %224, %223 : tensor<32768x1024xf32>
    %226 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %227 = stablehlo.divide %225, %226 : tensor<32768x1024xf32>
    %228 = stablehlo.add %216, %227 : tensor<32768x1024xf32>
    %229 = stablehlo.dot_general %228, %10, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %230 = stablehlo.transpose %229, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %231 = stablehlo.broadcast_in_dim %230, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %232 = stablehlo.pad %231, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_13 = stablehlo.constant dense<1> : tensor<i32>
    %233 = stablehlo.dynamic_update_slice %89, %232, %c_13, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %234 = stablehlo.dot_general %228, %12, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %235 = stablehlo.multiply %7, %234 : tensor<32768x1024xf32>
    %236 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %237 = stablehlo.multiply %236, %235 : tensor<32768x1024xf32>
    %238 = stablehlo.multiply %4, %4 : tensor<32768x1024xf32>
    %239 = stablehlo.negate %238 : tensor<32768x1024xf32>
    %240 = stablehlo.exponential %239 : tensor<32768x1024xf32>
    %241 = stablehlo.multiply %2, %234 : tensor<32768x1024xf32>
    %242 = stablehlo.multiply %240, %241 : tensor<32768x1024xf32>
    %243 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %244 = stablehlo.multiply %243, %242 : tensor<32768x1024xf32>
    %245 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %246 = stablehlo.multiply %245, %244 : tensor<32768x1024xf32>
    %247 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %248 = stablehlo.divide %246, %247 : tensor<32768x1024xf32>
    %249 = stablehlo.add %237, %248 : tensor<32768x1024xf32>
    %250 = stablehlo.dot_general %249, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %251 = stablehlo.transpose %250, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %252 = stablehlo.broadcast_in_dim %251, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %253 = stablehlo.pad %252, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %254 = stablehlo.dynamic_update_slice %89, %253, %c_7, %c_7, %c_7 : (tensor<8x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<8x1024x1024xf32>
    %255 = stablehlo.add %233, %254 : tensor<8x1024x1024xf32>
    %256 = stablehlo.add %212, %255 : tensor<8x1024x1024xf32>
    %257 = stablehlo.add %191, %256 : tensor<8x1024x1024xf32>
    %258 = stablehlo.add %170, %257 : tensor<8x1024x1024xf32>
    %259 = stablehlo.add %149, %258 : tensor<8x1024x1024xf32>
    %260 = stablehlo.add %128, %259 : tensor<8x1024x1024xf32>
    %261 = stablehlo.add %107, %260 : tensor<8x1024x1024xf32>
    return %88, %261 : tensor<f32>, tensor<8x1024x1024xf32>
  }
}
