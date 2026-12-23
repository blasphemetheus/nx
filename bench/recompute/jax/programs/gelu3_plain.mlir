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
      %97 = stablehlo.add %arg4, %arg3 : tensor<f32>
      stablehlo.return %97 : tensor<f32>
    }
    %cst_3 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %34 = stablehlo.broadcast_in_dim %cst_3, dims = [] : (tensor<f32>) -> tensor<3x1024x1024xf32>
    %cst_4 = stablehlo.constant dense<5.000000e-01> : tensor<f32>
    %35 = stablehlo.broadcast_in_dim %cst_4, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %36 = stablehlo.multiply %35, %29 : tensor<32768x1024xf32>
    %cst_5 = stablehlo.constant dense<1.12837923> : tensor<f32>
    %37 = stablehlo.multiply %26, %26 : tensor<32768x1024xf32>
    %38 = stablehlo.negate %37 : tensor<32768x1024xf32>
    %39 = stablehlo.exponential %38 : tensor<32768x1024xf32>
    %40 = stablehlo.multiply %39, %24 : tensor<32768x1024xf32>
    %41 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %42 = stablehlo.multiply %41, %40 : tensor<32768x1024xf32>
    %43 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %44 = stablehlo.multiply %43, %42 : tensor<32768x1024xf32>
    %45 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %46 = stablehlo.divide %44, %45 : tensor<32768x1024xf32>
    %47 = stablehlo.add %36, %46 : tensor<32768x1024xf32>
    %48 = stablehlo.dot_general %47, %21, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %49 = stablehlo.transpose %48, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %50 = stablehlo.broadcast_in_dim %49, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %cst_6 = stablehlo.constant dense<0.000000e+00> : tensor<f32>
    %51 = stablehlo.pad %50, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c = stablehlo.constant dense<2> : tensor<i32>
    %c_7 = stablehlo.constant dense<0> : tensor<i32>
    %52 = stablehlo.dynamic_update_slice %34, %51, %c, %c_7, %c_7 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %53 = stablehlo.dot_general %47, %23, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %54 = stablehlo.multiply %18, %53 : tensor<32768x1024xf32>
    %55 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %56 = stablehlo.multiply %55, %54 : tensor<32768x1024xf32>
    %57 = stablehlo.multiply %15, %15 : tensor<32768x1024xf32>
    %58 = stablehlo.negate %57 : tensor<32768x1024xf32>
    %59 = stablehlo.exponential %58 : tensor<32768x1024xf32>
    %60 = stablehlo.multiply %13, %53 : tensor<32768x1024xf32>
    %61 = stablehlo.multiply %59, %60 : tensor<32768x1024xf32>
    %62 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %63 = stablehlo.multiply %62, %61 : tensor<32768x1024xf32>
    %64 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %65 = stablehlo.multiply %64, %63 : tensor<32768x1024xf32>
    %66 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %67 = stablehlo.divide %65, %66 : tensor<32768x1024xf32>
    %68 = stablehlo.add %56, %67 : tensor<32768x1024xf32>
    %69 = stablehlo.dot_general %68, %10, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %70 = stablehlo.transpose %69, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %71 = stablehlo.broadcast_in_dim %70, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %72 = stablehlo.pad %71, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %c_8 = stablehlo.constant dense<1> : tensor<i32>
    %73 = stablehlo.dynamic_update_slice %34, %72, %c_8, %c_7, %c_7 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %74 = stablehlo.dot_general %68, %12, contracting_dims = [1] x [1], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<1024x1024xf32>) -> tensor<32768x1024xf32>
    %75 = stablehlo.multiply %7, %74 : tensor<32768x1024xf32>
    %76 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %77 = stablehlo.multiply %76, %75 : tensor<32768x1024xf32>
    %78 = stablehlo.multiply %4, %4 : tensor<32768x1024xf32>
    %79 = stablehlo.negate %78 : tensor<32768x1024xf32>
    %80 = stablehlo.exponential %79 : tensor<32768x1024xf32>
    %81 = stablehlo.multiply %2, %74 : tensor<32768x1024xf32>
    %82 = stablehlo.multiply %80, %81 : tensor<32768x1024xf32>
    %83 = stablehlo.broadcast_in_dim %cst, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %84 = stablehlo.multiply %83, %82 : tensor<32768x1024xf32>
    %85 = stablehlo.broadcast_in_dim %cst_5, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %86 = stablehlo.multiply %85, %84 : tensor<32768x1024xf32>
    %87 = stablehlo.broadcast_in_dim %cst_1, dims = [] : (tensor<f32>) -> tensor<32768x1024xf32>
    %88 = stablehlo.divide %86, %87 : tensor<32768x1024xf32>
    %89 = stablehlo.add %77, %88 : tensor<32768x1024xf32>
    %90 = stablehlo.dot_general %89, %arg2, contracting_dims = [0] x [0], precision = [DEFAULT, DEFAULT] : (tensor<32768x1024xf32>, tensor<32768x1024xf32>) -> tensor<1024x1024xf32>
    %91 = stablehlo.transpose %90, dims = [1, 0] : (tensor<1024x1024xf32>) -> tensor<1024x1024xf32>
    %92 = stablehlo.broadcast_in_dim %91, dims = [1, 2] : (tensor<1024x1024xf32>) -> tensor<1x1024x1024xf32>
    %93 = stablehlo.pad %92, %cst_6, low = [0, 0, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1024x1024xf32>, tensor<f32>) -> tensor<1x1024x1024xf32>
    %94 = stablehlo.dynamic_update_slice %34, %93, %c_7, %c_7, %c_7 : (tensor<3x1024x1024xf32>, tensor<1x1024x1024xf32>, tensor<i32>, tensor<i32>, tensor<i32>) -> tensor<3x1024x1024xf32>
    %95 = stablehlo.add %73, %94 : tensor<3x1024x1024xf32>
    %96 = stablehlo.add %52, %95 : tensor<3x1024x1024xf32>
    return %33, %96 : tensor<f32>, tensor<3x1024x1024xf32>
  }
}
