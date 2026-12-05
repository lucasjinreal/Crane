// SPDX-License-Identifier: MIT

//! NVFP4 (ggml type 40) on a released GGUF: the extended reader finds every
//! NVFP4 tensor at the right size, and real blocks decode exactly as ggml's
//! `dequantize_row_nvfp4` decodes them.
//!
//! Run with `CRANE_INKLING_GGUF=/path/to/Inkling-2-Mini-UD-Q4_K_M.gguf`
//! (unsloth/Inkling-2-Mini-GGUF, 16610544608 bytes; the pinned hash is for
//! that file). Set `CRANE_NVFP4_DUMP=/path/blocks.bin` to also write the
//! probed blocks, e.g. to re-derive the hash with ggml's decoder.

use std::collections::BTreeMap;

use crane_core::quantized::extended_gguf::read_content;
use crane_core::quantized::gguf_file::mmap_gguf_file;
use crane_core::quantized::iquant::IQuantType;

/// Tensor whose first blocks are probed.
const PROBE: &str = "blk.0.ffn_down_exps.weight";
const PROBE_BLOCKS: usize = 64;
/// FNV-1a over the `f32` bits of ggml `dequantize_row_nvfp4` on those blocks.
const PROBE_HASH: u64 = 0x7f6e_7c15_a7f3_6325;

#[test]
#[ignore = "needs CRANE_INKLING_GGUF pointing to Inkling-2-Mini-UD-Q4_K_M.gguf"]
fn released_nvfp4_tensors_load_and_decode_like_ggml() {
    let path = std::env::var("CRANE_INKLING_GGUF").expect("set CRANE_INKLING_GGUF");
    let mmap = mmap_gguf_file(&path).expect("mmap");
    let (ct, extended) = read_content(mmap.as_ref()).expect("read GGUF header");

    let nvfp4: BTreeMap<_, _> = extended
        .iquant
        .iter()
        .filter(|(_, info)| info.ty == IQuantType::Nvfp4)
        .collect();
    // 20 of the 24 layers keep gate_up and down experts in NVFP4.
    assert_eq!(nvfp4.len(), 40, "NVFP4 tensors found");

    // Every tensor's data offset, to check each NVFP4 tensor ends at or
    // before the next one starts.
    let mut offsets: Vec<u64> = ct.tensor_infos.values().map(|t| t.offset).collect();
    offsets.extend(extended.iquant.values().map(|t| t.offset));
    offsets.sort_unstable();
    let data_len = mmap.len() as u64 - ct.tensor_data_offset;
    for (name, info) in &nvfp4 {
        let elems: usize = info.shape.iter().product();
        assert_eq!(elems % info.ty.block_size(), 0, "{name}: partial block");
        let bytes = (elems / info.ty.block_size() * info.ty.block_bytes()) as u64;
        let next = offsets
            .iter()
            .copied()
            .find(|&o| o > info.offset)
            .unwrap_or(data_len);
        assert!(
            info.offset + bytes <= next,
            "{name}: {bytes} bytes overrun the next tensor"
        );
        // The second-level (per-expert) scale the checkpoint pairs with it.
        let scale = name.replace(".weight", ".scale");
        let experts = info.shape[0];
        let scale_info = ct
            .tensor_infos
            .get(&scale)
            .unwrap_or_else(|| panic!("{scale} missing"));
        assert_eq!(scale_info.shape.dims(), [experts], "{scale} shape");
    }

    let info = nvfp4.get(&PROBE.to_string()).expect("probe tensor");
    let ty = info.ty;
    let start = (ct.tensor_data_offset + info.offset) as usize;
    let blocks = &mmap[start..start + PROBE_BLOCKS * ty.block_bytes()];
    if let Ok(dump) = std::env::var("CRANE_NVFP4_DUMP") {
        std::fs::write(dump, blocks).expect("write dump");
    }
    let mut out = vec![0f32; PROBE_BLOCKS * ty.block_size()];
    ty.dequantize(blocks, &mut out);
    assert!(out.iter().all(|v| v.is_finite()), "non-finite weight");
    assert!(out.iter().any(|&v| v != 0.0), "all-zero weights");
    let hash = out.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0000_0100_0000_01b3)
    });
    assert_eq!(hash, PROBE_HASH, "decode differs from ggml: {hash:#018x}");
}
