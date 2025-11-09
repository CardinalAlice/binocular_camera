- ONNX转换为ENGINE文件

  trtexec --onnx=rt_model_simplified.onnx --saveEngine=rt_model_simplified_256.engine --minShapes=left:1x3x1199x1919,right:1x3x1199x1919 --optShapes=left:1x3x1199x1919,right:1x3x1199x1919 --maxShapes=left:1x3x1199x1919,right:1x3x1199x1919

  _Todo：_
  
  有些尺寸不会成功推理，会报错：Error Code 4: API Usage Error (IConcatenationLayer /feature/deconv32_16/Concat: /feature/deconv32_16/Concat: axis 2 dimensions must be equal for concatenation on axis 1. Dimensions are 76 and 75.)

  成功的尺寸：255\*255,480\*640，960\*1280，1440\*1920，长宽好像要保持一定的比例？