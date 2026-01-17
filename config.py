DATA_DIR = "data"

RAW_DIR = f"{DATA_DIR}/inputs"

RGB_TRAIN_DIR = f"{DATA_DIR}/rgb_train"
RGB_TEST_DIR  = f"{DATA_DIR}/rgb_test"

GRAY_TRAIN_DIR = f"{DATA_DIR}/gray_train"
GRAY_TEST_DIR  = f"{DATA_DIR}/gray_test"

NOISY_TRAIN_DIR = f"{DATA_DIR}/noisy_train"
NOISY_TEST_DIR  = f"{DATA_DIR}/noisy_test"

OUTPUT_DIR = f"{DATA_DIR}/outputs"
DENOISED_GRAY_DIR = f"{OUTPUT_DIR}/denoised_gray"
COLORED_PRED_DIR  = f"{OUTPUT_DIR}/colored_predicted"
COLORED_REF_DIR   = f"{OUTPUT_DIR}/colored_reference"
COMPARISON_DIR    = f"{OUTPUT_DIR}/comparison"

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 80
NOISE_FACTOR = 0.05
