const { getDefaultConfig, mergeConfig } = require('@react-native/metro-config');

/**
 * Metro configuration
 * https://reactnative.dev/docs/metro
 *
 * `tflite` is added to the asset extensions so the model can be loaded with
 * `require('./src/assets/eye_state_model.tflite')` (react-native-fast-tflite).
 *
 * @type {import('@react-native/metro-config').MetroConfig}
 */
const config = {
  resolver: {
    assetExts: [...getDefaultConfig(__dirname).resolver.assetExts, 'tflite'],
  },
};

module.exports = mergeConfig(getDefaultConfig(__dirname), config);
