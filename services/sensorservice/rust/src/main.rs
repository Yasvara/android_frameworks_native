// SPDX-License-Identifier: Apache-2.0
//! Yasvara OS `sensorservice` daemon entry point.

fn main() {
    #[cfg(feature = "binder_bridge")]
    {
        if let Err(err) = sensorservice_rs::bridge::init_hal() {
            eprintln!("sensorservice_rs: failed to init AIDL HAL: {err:?}");
            std::process::exit(1);
        }
        if let Err(err) = sensorservice_rs::bridge::start_binder_service() {
            eprintln!("sensorservice_rs: binder service exited with error: {err:?}");
            std::process::exit(1);
        }
    }

    #[cfg(not(feature = "binder_bridge"))]
    {
        let engine = sensorservice_rs::service::SensorServiceEngine::new();
        println!("sensorservice_rs (host standalone mode)\n{}", engine.dump_summary());
    }
}
