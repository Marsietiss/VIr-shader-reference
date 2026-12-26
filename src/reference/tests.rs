//! The reference by itself, on programs whose answers are known without it.

use super::{Dispatch, Memory, Order, Run, Start, run, run_from};

const END: u32 = 0xBF81_0000;
const BARRIER: u32 = 0xBF8A_0000;

fn v(n: u32) -> u32 {
    256 + n
}
fn sop1(op: u32, d: u32, s: u32) -> u32 {
    0xBE80_0000 | d << 16 | op << 8 | s
}
fn sopp(op: u32, imm: i16) -> u32 {
    0xBF80_0000 | op << 16 | u32::from(imm as u16)
}
fn vop1(op: u32, d: u32, s: u32) -> u32 {
    0x7E00_0000 | d << 17 | op << 9 | s
}
fn vop2(op: u32, d: u32, a: u32, b: u32) -> u32 {
    op << 25 | d << 17 | b << 9 | a
}
fn vopc(op: u32, a: u32, b: u32) -> u32 {
    0x7C00_0000 | op << 17 | b << 9 | a
}
fn ds(op: u32, dst: u32, addr: u32, data: u32, offset: u32) -> [u32; 2] {
    [0x36 << 26 | op << 18 | offset, dst << 24 | data << 8 | addr]
}

fn go(words: &[u32], wave64: bool, threads: u32, order: Order) -> Result<Run, String> {
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d = Dispatch {
        wave64,
        vgprs: 16,
        threads: [threads, 1, 1],
        sgprs: vec![0; 8],
        ids: 1,
        lds_bytes: 1024,
        float_mode: 0xC0,
        order,
        limit: 1 << 20,
    };
    run(&code, &d, &mut Memory::default())
}

fn dwords(r: &Run) -> Vec<u32> {
    r.lds.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Stores `v[value]` at four times the thread id (in v0).
fn store_by_id(value: u32) -> Vec<u32> {
    let mut w = vec![vop2(0x1a, 15, 130, 0)]; // v_lshlrev_b32 v15, 2, v0
    w.extend(ds(0x0d, 0, 15, value, 0)); // ds_write_b32
    w.push(END);
    w
}

#[test]
fn a_loop_runs_each_lane_its_own_number_of_times() {
    // v1 = 0; while v2 < id { v1 += id; v2 += 1 }  => id * id
    let mut w = vec![
        vop1(1, 1, 128),
        vop1(1, 2, 128),
        sop1(0x04, 10, 126),     // s_mov_b64 s[10:11], exec
        vopc(0xd1, v(2), 0),     // (loop) v_cmpx_lt_u32 v2, v0
        sopp(8, 3),              // s_cbranch_execz +3
        vop2(0x25, 1, v(1), 0),  // v_add_nc_u32 v1, v1, v0
        vop2(0x25, 2, 129, 2),   // v_add_nc_u32 v2, 1, v2
        sopp(2, -5),             // s_branch loop
        sop1(0x04, 126, 10),     // exec back
    ];
    w.extend(store_by_id(1));
    for wave64 in [false, true] {
        let r = go(&w, wave64, 64, Order::Forward).expect("run");
        let got = dwords(&r);
        for id in 0..64u32 {
            assert_eq!(got[id as usize], id * id, "wave64 {wave64}, lane {id}");
        }
    }
}

#[test]
fn a_barrier_makes_the_result_the_same_in_every_order_and_its_absence_does_not() {
    // Each thread writes its id, then reads its neighbour's (id ^ 32: the other 32-lane wave).
    let program = |barrier: bool| {
        let mut w = vec![vop2(0x1a, 1, 130, 0)];
        w.extend(ds(0x0d, 0, 1, 0, 0));
        if barrier {
            w.push(BARRIER);
        }
        w.push(vop1(1, 3, 128 + 32));
        w.push(vop2(0x1d, 3, v(3), 0)); // v_xor_b32
        w.push(vop2(0x1a, 3, 130, 3));
        w.extend(ds(0x36, 4, 3, 0, 0)); // ds_read_b32
        w.push(vop2(0x1a, 15, 130, 0));
        w.extend(ds(0x0d, 0, 15, 4, 256));
        w.push(END);
        w
    };
    let with = program(true);
    for order in [Order::Forward, Order::Backward, Order::Mixed(3), Order::Mixed(77)] {
        let got = dwords(&go(&with, false, 64, order).expect("run"));
        for id in 0..64u32 {
            assert_eq!(got[64 + id as usize], id ^ 32, "{order:?}, lane {id}");
        }
    }
    // Must differ: without the barrier the first wave reads before the second wrote.
    let without = program(false);
    let a = dwords(&go(&without, false, 64, Order::Forward).expect("run"));
    let b = dwords(&go(&without, false, 64, Order::Backward).expect("run"));
    assert_ne!(a, b);
}

#[test]
fn two_lanes_that_write_one_place_show_in_another_order_of_the_lanes() {
    // Every lane writes its number to dword 0 of group memory; the last one stays.
    let mut w = ds(0x0d, 0, 1, 0, 0).to_vec();
    w.insert(0, vop1(1, 1, 128));
    w.push(BARRIER);
    w.push(vop1(1, 3, 128));
    w.extend(ds(0x36, 4, 3, 0, 0));
    w.extend(store_by_id(4));
    let last = |order| dwords(&go(&w, false, 32, order).expect("run"))[0];
    assert_eq!([Order::Forward, Order::Backward].map(last), [31, 0]);
    assert!([1, 2, 3].map(|s| last(Order::Mixed(s))).iter().any(|&x| x != 0 && x != 31));
}

#[test]
fn an_exited_lane_gives_a_swizzle_zero_and_keeps_its_own_register() {
    // exec = even lanes; v1 = swizzle(v0, pairs swapped); odd lanes keep 7.
    let mut w = vec![
        vop1(1, 1, 128 + 7),
        sop1(0x03, 126, 255),
        0x5555_5555,
    ];
    w.extend(ds(0x35, 1, 0, 0, 1 << 10 | 0x1f));
    w.push(sop1(0x03, 126, 193));
    w.extend(store_by_id(1));
    let got = dwords(&go(&w, false, 32, Order::Forward).expect("run"));
    for id in 0..32 {
        assert_eq!(got[id], if id % 2 == 0 { 0 } else { 7 }, "lane {id}");
    }
}

#[test]
fn a_fused_multiply_add_rounds_once_and_the_unfused_twice() {
    // (1 + 2^-12)^2 - (1 + 2^-11): 2^-24 fused, 0 unfused.
    let x = 0x3f80_0800u32;
    let m = 0xbf80_1000u32;
    for (op, want) in [(0x2b, 0x3380_0000u32), (0x1f, 0)] {
        let mut w = vec![vop1(1, 1, 255), x, vop1(1, 2, 255), m, vop2(op, 2, v(1), 1)];
        w.extend(store_by_id(2));
        let got = dwords(&go(&w, false, 1, Order::Forward).expect("run"));
        assert_eq!(got[0], want, "opcode {op:#x}");
    }
}

#[test]
fn a_float_packed_to_a_byte_rounds_to_even_and_stops_at_the_ends() {
    // v_cvt_pk_u8_f32 v3, v1, 3, v2 beside v2 = 0x11223344.
    for (x, byte) in [
        (124.75, 125), // (the planted fault: cut off, 124)
        (12.5, 12),
        (13.5, 14),
        (0.5, 0),
        (300., 255),
        (-1., 0),
        (f32::NAN, 0),
    ] {
        let mut w = vec![vop1(1, 1, 255), x.to_bits(), vop1(1, 2, 255), 0x1122_3344];
        w.extend([0xD55E_0003, v(1) | 131 << 9 | v(2) << 18]);
        w.extend(store_by_id(3));
        let r = go(&w, true, 64, Order::Forward).expect("run");
        assert_eq!(dwords(&r)[0], byte << 24 | 0x22_3344, "{x}");
        assert!(r.open.is_empty());
    }
}

#[test]
fn what_it_does_not_know_it_refuses_by_name() {
    let e = go(&[sopp(0x12, 1), END], false, 1, Order::Forward).unwrap_err();
    assert!(e.contains("s_trap"), "{e}");
    // An endless loop is given up, not waited for.
    let e = go(&[sopp(2, -1)], false, 1, Order::Forward).unwrap_err();
    assert!(e.contains("not ended"), "{e}");
}

/// Attribute x = 1, 2, 4 at the three vertices, w of it two halves; the words of `rest` after
/// v_interp_mov_f32 v2, p0 and the two steps into v3.
fn pixel(rest: &[u32], i: f32, j: f32) -> Result<Run, String> {
    let interp = |op: u32, dst: u32, src: u32, chan: u32| 0x32 << 26 | dst << 18 | op << 16 | chan << 8 | src;
    let mut words = vec![interp(2, 2, 2, 0), interp(0, 3, 0, 0), interp(1, 3, 1, 0)];
    words.extend(rest);
    words.push(END);
    let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let d = Dispatch {
        wave64: false,
        vgprs: 16,
        threads: [4, 1, 1],
        sgprs: vec![0; 8],
        ids: 0,
        lds_bytes: 0,
        float_mode: 0xC0,
        order: Order::Forward,
        limit: 100,
    };
    let f = f32::to_bits;
    // w: P0 1.0 high and 2.0 low, P10 0.5 high and 2^-11 low, P20 2^-11 high and 0 low
    let x = [[f(1.0), 0, 0, 0x3c00_4000], [f(1.0), 0, 0, 0x3800_1000], [f(3.0), 0, 0, 0x1000_0000]];
    let start = Start { vgprs: vec![vec![f(i); 4], vec![f(j); 4]], params: vec![x], ..Start::default() };
    run_from(&code, &d, &start, &mut Memory::default())
}

#[test]
fn an_attribute_is_interpolated_with_one_rounding_a_step() {
    let exp = |target: u32, en: u32, compr: u32, regs: u32| [0x3E << 26 | 1 << 12 | 1 << 11 | compr << 10 | target << 4 | en, regs];
    let r = pixel(&exp(0, 0x3, 0, 0x0302), 0.25, 0.5).expect("a run");
    let [e] = r.exports.as_slice() else { panic!("{:?}", r.exports) };
    assert!(e.target == 0 && e.done && e.valid_mask && e.lanes == 0xf && !e.halves && e.channels[2].is_none());
    let at = |c: usize| e.channels[c].as_ref().map(|v| f32::from_bits(v[3]));
    // 1 + 0.25 * 1 + 0.5 * 3
    assert_eq!((at(0), at(1)), (Some(1.0), Some(2.75)));
    // fused: -1 + 3 * the single next to 1/3 is 2^-25; with the product rounded first it is 0
    let r = pixel(&exp(0, 0x2, 0, 0x0300), -2.0, f32::from_bits(0x3eaa_aaab)).expect("a run");
    assert_eq!(r.exports[0].channels[1].as_ref().unwrap()[0], 0x3300_0000);
    // the halves: high 1 + 0.5 * 0.5 + 2^-11 * 1 is 1.25 + 2^-11, a tie of the half's steps of
    // 2^-10 that goes to the even 1.25; low 2 + 0.5 * 2^-11 is 2 in a half
    let vop3 = |op: u32, opsel: u32, high: u32, src1: u32, src2: u32, dst: u32| {
        [0xD400_0000 | op << 16 | opsel << 11 | dst, src2 << 18 | src1 << 9 | high << 8 | 3 << 6]
    };
    let mut rest = Vec::new();
    rest.extend(vop3(0x342, 0, 1, v(0), 0, 4)); // v_interp_p1ll_f16 v4, v0, attr0.w high
    rest.extend(vop3(0x35a, 8, 1, v(1), v(4), 5)); // v_interp_p2_f16 v5.h, v1, attr0.w high, v4
    rest.extend(vop3(0x342, 0, 0, v(0), 0, 4));
    rest.extend(vop3(0x35a, 0, 0, v(1), v(4), 5));
    rest.extend(exp(1, 0x3, 1, 0x05));
    let r = pixel(&rest, 0.5, 1.0).expect("a run");
    let e = &r.exports[0];
    assert!(e.halves && e.target == 1);
    assert_eq!((e.channels[0].as_ref().unwrap()[0], e.channels[1].as_ref().unwrap()[0]), (0x4000, 0x3d00));
}

#[test]
fn an_export_keeps_its_lanes_and_an_attribute_not_given_is_refused() {
    // exec = 5; exp mrt0 v2; then attr 1, which no one gave
    let words = [sop1(3, 126, 133), 0x3E << 26 | 1 << 4 | 1, 2];
    let r = pixel(&words, 0.0, 0.0).expect("a run");
    let one = 1f32.to_bits();
    assert_eq!(r.exports[0].lanes, 5);
    assert_eq!(r.exports[0].channels[0].as_ref().unwrap()[..4], [one, 0, one, 0]);
    let e = pixel(&[0x32 << 26 | 6 << 18 | 2 << 16 | 1 << 10 | 2], 0.0, 0.0).expect_err("no such attribute");
    assert!(e.contains("attribute 1"), "{e}");
}

#[test]
fn a_place_below_zero_and_the_offset_that_brings_it_back_is_inside() {
    // v15 = 4 * id - 16, then v0 stored at v15 + 16: the first four lanes' places are below 0.
    let mut w = vec![vop2(0x1a, 15, 130, 0), vop2(0x25, 15, 208, 15)];
    w.extend(ds(0x0d, 0, 15, 0, 16));
    // (the two-place form: v0 + 7 at 4 * id + 256 and 4 * id + 384)
    w.push(vop2(0x25, 1, 135, 0));
    w.extend([0x36 << 26 | 0x0e << 18 | 100 << 8 | 68, 1 << 16 | 1 << 8 | 15]);
    w.push(END);
    let got = dwords(&go(&w, false, 32, Order::Forward).expect("run"));
    for id in 0..32 {
        assert_eq!([got[id], got[64 + id], got[96 + id]], [id as u32, id as u32 + 7, id as u32 + 7], "lane {id}");
    }
}

#[test]
fn an_index_whose_byte_passes_32_bits_is_counted_and_past_the_view() {
    // v1 = 7; v1 = the view's record v2 (idxen); lds[4 * id] = v1
    let go = |index: u32| {
        let mut w = vec![vop1(1, 1, 135), vop1(1, 2, 255), index]; // v_mov_b32
        w.extend([0x38 << 26 | 0x0C << 18 | 1 << 13, 128 << 24 | 1 << 8 | 2]); // buffer_load_dword v1, v2, s[0:3], 0 idxen
        w.extend(store_by_id(1));
        let code: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        let mut sgprs = vec![0x10000, 16 << 16, 4, 0xFAC | 20 << 12];
        sgprs.resize(8, 0);
        let d = Dispatch { wave64: false, vgprs: 16, threads: [2, 1, 1], sgprs, ids: 1, lds_bytes: 1024, float_mode: 0xC0, order: Order::Forward, limit: 1 << 20 };
        super::past::taken();
        let r = run(&code, &d, &mut Memory(vec![(0x10000, 9u32.to_le_bytes().repeat(16))])).unwrap();
        (dwords(&r)[..2].to_vec(), super::past::taken()[&(0x10000, 16)])
    };
    let asked = |all, past_32, past_31, inside, most| super::past::Asked { all, past_32, past_31, inside, most };
    assert_eq!(go(3), (vec![9, 9], asked(2, 0, 0, 0, 3)));
    // (a 32-bit byte would be 16 here, record 1 of the view)
    assert_eq!(go(0x1000_0001), (vec![0, 0], asked(2, 2, 2, 2, 0x1000_0001)));
    assert_eq!(go(0x0800_0000), (vec![0, 0], asked(2, 0, 2, 0, 0x0800_0000)));
}

#[test]
fn a_first_lane_read_tells_whether_the_lanes_part() {
    // s0 = first(v0), the thread's number: parted; v1 = 7, s1 = first(v1): one value
    let w = [vop1(2, 0, v(0)), vop1(1, 1, 135), vop1(2, 1, v(1)), END];
    super::past::firsts();
    go(&w, false, 8, Order::Forward).unwrap();
    let first = |waves, parted| super::past::First { waves, parted };
    assert_eq!(super::past::firsts().into_iter().collect::<Vec<_>>(), [(4, first(1, 1)), (12, first(1, 0))]);
    // (a wave with one lane on decides nothing)
    go(&w, false, 1, Order::Forward).unwrap();
    assert!(super::past::firsts().is_empty());
}
