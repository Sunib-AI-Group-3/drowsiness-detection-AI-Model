/**
 * Eye-model loading (runs on the JS thread; the model object itself is a
 * thread-safe Nitro HybridObject usable inside worklets).
 *
 * Uses TFLite CPU (XNNPACK FP32) on both Android and iOS for exact IEEE-754
 * parity (max diff 1.8e-07) with the desktop Keras model `fif_model_eyes.keras`,
 * avoiding mobile OpenCL GPU delegate driver saturation bugs on BatchNorm/Sub ops.
 */
import { Platform } from 'react-native';
import { loadTensorflowModel, TensorflowModel } from 'react-native-fast-tflite';

const MODEL_SRC = (require as any)('../assets/eye_state_model.tflite') as number;

export interface LoadedEyeModel {
  model: TensorflowModel;
  backend: string;
}

export async function loadEyeModel(): Promise<LoadedEyeModel> {
  const model = await loadTensorflowModel(MODEL_SRC, []);
  return {
    model,
    backend: Platform.OS === 'android' ? 'TFLite CPU (FP32)' : 'TFLite CPU (XNNPACK)',
  };
}
