/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SsRustFusion SsRustFusion;

SsRustFusion* ss_rs_fusion_new(int32_t mode);
void ss_rs_fusion_free(SsRustFusion* ptr);
void ss_rs_fusion_init(SsRustFusion* ptr, int32_t mode);
void ss_rs_fusion_handle_gyro(SsRustFusion* ptr, float wx, float wy, float wz, float dt);
int32_t ss_rs_fusion_handle_acc(SsRustFusion* ptr, float ax, float ay, float az, float dt);
int32_t ss_rs_fusion_handle_mag(SsRustFusion* ptr, float mx, float my, float mz);
bool ss_rs_fusion_has_estimate(const SsRustFusion* ptr);
void ss_rs_fusion_get_attitude(const SsRustFusion* ptr, float out_xyzw[4]);
void ss_rs_fusion_get_bias(const SsRustFusion* ptr, float out_xyz[3]);
void ss_rs_fusion_get_rotation_matrix(const SsRustFusion* ptr, float out_col_major_9[9]);

#ifdef __cplusplus
}
#endif
