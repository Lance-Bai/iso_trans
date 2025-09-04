// 标准库
use std::{collections::HashMap, mem::swap, time::Instant};

// 第三方库
use aligned_vec::ABox;
use concrete_fft::c64;
use itertools::izip;

// refined_tfhe_lhe 库
use refined_tfhe_lhe::{
    gen_all_auto_keys, generate_scheme_switching_key, glwe_ciphertext_monic_monomial_div_assign,
    keygen_pbs_with_glwe_ds, keyswitch_lwe_ciphertext_by_glwe_keyswitch,
    lwe_msb_bit_to_glev_by_trace_with_preprocessing, switch_scheme, AutomorphKey,
    FourierGlweKeyswitchKey, AES_SET_1,
};

// tfhe::core_crypto 相关
use tfhe::core_crypto::{
    fft_impl::fft64::crypto::wop_pbs::{vertical_packing, vertical_packing_scratch},
    prelude::*,
    seeders::new_seeder,
};

// tfhe::boolean::prelude
use tfhe::boolean::prelude::{
    DecompositionBaseLog, DecompositionLevelCount, GlweDimension, PolynomialSize, StandardDev,
};

// tfhe::core_crypto::fft_impl::fft64::crypto
use tfhe::core_crypto::fft_impl::fft64::crypto::{
    bootstrap::FourierLweBootstrapKeyView,
    ggsw::{FourierGgswCiphertextListMutView, FourierGgswCiphertextListView},
};

// tfhe::core_crypto::prelude
use tfhe::core_crypto::prelude::{
    add_external_product_assign, allocate_and_encrypt_new_lwe_ciphertext,
    allocate_and_trivially_encrypt_new_glwe_ciphertext,
    convert_standard_ggsw_ciphertext_to_fourier, extract_lwe_sample_from_glwe_ciphertext,
    glwe_ciphertext_sub_assign, lwe_ciphertext_add_assign, ActivatedRandomGenerator, CastInto,
    CiphertextModulus, ComputationBuffers, ContiguousEntityContainer, ContiguousEntityContainerMut,
    EncryptionRandomGenerator, Fft, FourierGgswCiphertextList, GgswCiphertextCount,
    GgswCiphertextList, GlweCiphertext, GlweCiphertextCount, GlweCiphertextList,
    GlweCiphertextListMutView, LutCountLog, LweCiphertext, LweCiphertextCount, LweCiphertextList,
    LweCiphertextListMutView, LweSecretKey, MonomialDegree, Plaintext, PlaintextList,
    PolynomialCount, PolynomialList, SecretRandomGenerator,
};

const BYTESIZE: usize = 8;
const LUT_INPUT_SIZE: usize = 16;
fn main() {
    let param = *AES_SET_1;

    let lwe_dimension = param.lwe_dimension();
    let lwe_modular_std_dev = param.lwe_modular_std_dev();
    let glwe_dimension = param.glwe_dimension();
    let polynomial_size = param.polynomial_size();
    let glwe_modular_std_dev = param.glwe_modular_std_dev();
    let pbs_base_log = param.pbs_base_log();
    let pbs_level = param.pbs_level();
    let glwe_ds_base_log = param.glwe_ds_base_log();
    let glwe_ds_level = param.glwe_ds_level();
    let common_polynomial_size = param.common_polynomial_size();
    let fft_type_ds = param.fft_type_ds();
    let auto_base_log = param.auto_base_log();
    let auto_level = param.auto_level();
    let fft_type_auto = param.fft_type_auto();
    let ss_base_log = param.ss_base_log();
    let ss_level = param.ss_level();
    let cbs_base_log = param.cbs_base_log();
    let cbs_level = param.cbs_level();
    let log_lut_count = param.log_lut_count();
    let ciphertext_modulus = param.ciphertext_modulus();

    // Set random generators and buffers
    let mut boxed_seeder = new_seeder();
    let seeder = boxed_seeder.as_mut();

    let mut secret_generator =
        SecretRandomGenerator::<ActivatedRandomGenerator>::new(seeder.seed());
    let mut encryption_generator =
        EncryptionRandomGenerator::<ActivatedRandomGenerator>::new(seeder.seed(), seeder);

    // Generate keys
    let (lwe_sk, glwe_sk, lwe_sk_after_ks, fourier_bsk, fourier_ksk) = keygen_pbs_with_glwe_ds(
        lwe_dimension,
        glwe_dimension,
        polynomial_size,
        lwe_modular_std_dev,
        glwe_modular_std_dev,
        pbs_base_log,
        pbs_level,
        glwe_ds_base_log,
        glwe_ds_level,
        common_polynomial_size,
        fft_type_ds,
        ciphertext_modulus,
        &mut secret_generator,
        &mut encryption_generator,
    );
    let fourier_bsk = fourier_bsk.as_view();

    let ss_key = generate_scheme_switching_key(
        &glwe_sk,
        ss_base_log,
        ss_level,
        glwe_modular_std_dev,
        ciphertext_modulus,
        &mut encryption_generator,
    );
    let ss_key = ss_key.as_view();

    let auto_keys = gen_all_auto_keys(
        auto_base_log,
        auto_level,
        fft_type_auto,
        &glwe_sk,
        glwe_modular_std_dev,
        &mut encryption_generator,
    );
    /////////////////////////
    let num_lut_in_vp = (1 << LUT_INPUT_SIZE) / polynomial_size.0;

    let fft = Fft::new(polynomial_size);
    let mut buffer: ComputationBuffers = ComputationBuffers::new();
    buffer.resize(
        vertical_packing_scratch::<u64>(
            glwe_dimension.to_glwe_size(),
            polynomial_size,
            PolynomialCount(num_lut_in_vp),
            LUT_INPUT_SIZE,
            fft.as_view(),
        )
        .unwrap()
        .unaligned_bytes_required(),
    );

    let one_byte_lwe_cipher: Vec<LweCiphertext<Vec<u64>>> = vec![
        LweCiphertext::new(
            0u64,
            fourier_bsk.output_lwe_dimension().to_lwe_size(),
            ciphertext_modulus,
        );
        8
    ];
    let plain_lut = [0u8; 256];
    let poly_lut = get_round_keys(
        plain_lut,
        polynomial_size,
        glwe_dimension,
        ciphertext_modulus,
    );
    let mut he_state = vec![one_byte_lwe_cipher.clone(); 8];
    let mut he_state_other = vec![one_byte_lwe_cipher.clone(); 8];
    let wk_xor = vec![one_byte_lwe_cipher.clone(); 4];
    let sk_xor = vec![one_byte_lwe_cipher.clone(); 64];
    let wk_add = vec![poly_lut.clone(); 4];
    let sk_add = vec![poly_lut.clone(); 64];
    let add_table = get_add_lut(polynomial_size, glwe_dimension, ciphertext_modulus);
    let abbtable = add_table.iter().map(|pl| pl.as_view()).collect::<Vec<_>>();
    /////////////////////////
    for e in he_state.iter() {
        he_state_other.push(encrypt_a_byte(
            0u8,
            &glwe_sk.as_lwe_secret_key(),
            glwe_modular_std_dev,
            ciphertext_modulus,
            &mut encryption_generator,
        ));
    }

    /////////////////////////
    println!("start eval");
    let start = Instant::now();
    swap(&mut he_state, &mut he_state_other);
    // P0 pre_process
    mod_8bit_add_plain(
        &mut he_state[0],
        wk_add[0].clone(),
        fourier_bsk,
        &fourier_ksk,
        &auto_keys,
        ss_key,
        cbs_base_log,
        cbs_level,
        log_lut_count,
    );
    // P2 pre_process
    byte_xor(&mut he_state[2], &wk_xor[0]);
    // P4 pre_process
    mod_8bit_add_plain(
        &mut he_state[4],
        wk_add[1].clone(),
        fourier_bsk,
        &fourier_ksk,
        &auto_keys,
        ss_key,
        cbs_base_log,
        cbs_level,
        log_lut_count,
    );
    // P6 pre_process
    byte_xor(&mut he_state[6], &wk_xor[1]);

    for i in 0_usize..32 {
        // P1
        he_state_other[1].clone_from(&he_state[0]);
        // P3
        he_state_other[3].clone_from(&he_state[2]);
        // P5
        he_state_other[5].clone_from(&he_state[4]);
        // P7
        he_state_other[7].clone_from(&he_state[6]);
        // P0
        he_state_other[0] = he_state_other[7].clone();
        f0(&mut he_state_other[0]);
        mod_8bit_add_plain(
            &mut he_state_other[0],
            sk_add[2 * i + 1].clone(),
            fourier_bsk,
            &fourier_ksk,
            &auto_keys,
            ss_key,
            cbs_base_log,
            cbs_level,
            log_lut_count,
        );
        byte_xor(&mut he_state_other[0], &he_state[7]);

        // P2
        he_state_other[2] = he_state_other[1].clone();
        f1(&mut he_state_other[2]);
        byte_xor(&mut he_state_other[2], &sk_xor[i * 2 + 1]);
        mod_8bit_add(
            &mut he_state_other[2],
            &he_state[1],
            abbtable.clone(),
            fourier_bsk,
            &fourier_ksk,
            &auto_keys,
            ss_key,
            cbs_base_log,
            cbs_level,
            log_lut_count,
            fft.clone(),
            &mut buffer,
        );

        // P4
        he_state_other[4] = he_state_other[3].clone();
        f0(&mut he_state_other[4]);
        mod_8bit_add_plain(
            &mut he_state_other[4],
            sk_add[2 * i].clone(),
            fourier_bsk,
            &fourier_ksk,
            &auto_keys,
            ss_key,
            cbs_base_log,
            cbs_level,
            log_lut_count,
        );
        byte_xor(&mut he_state_other[4], &he_state[3]);

        // P6
        he_state_other[6] = he_state_other[5].clone();
        f1(&mut he_state_other[6]);
        byte_xor(&mut he_state_other[6], &sk_xor[i * 2]);
        mod_8bit_add(
            &mut he_state_other[6],
            &he_state[5],
            abbtable.clone(),
            fourier_bsk,
            &fourier_ksk,
            &auto_keys,
            ss_key,
            cbs_base_log,
            cbs_level,
            log_lut_count,
            fft.clone(),
            &mut buffer,
        );
        swap(&mut he_state, &mut he_state_other);
    }
    // P0 pre_process
    mod_8bit_add_plain(
        &mut he_state[0],
        wk_add[2].clone(),
        fourier_bsk,
        &fourier_ksk,
        &auto_keys,
        ss_key,
        cbs_base_log,
        cbs_level,
        log_lut_count,
    );
    // P2 pre_process
    byte_xor(&mut he_state[2], &wk_xor[2]);
    // P4 pre_process
    mod_8bit_add_plain(
        &mut he_state[4],
        wk_add[3].clone(),
        fourier_bsk,
        &fourier_ksk,
        &auto_keys,
        ss_key,
        cbs_base_log,
        cbs_level,
        log_lut_count,
    );
    // P6 pre_process
    byte_xor(&mut he_state[6], &wk_xor[3]);
    let duration = start.elapsed();
    println!("Time elapsed in eval() is: {:?}", duration);

    println!("Finished!");
}

fn f0(in_byte: &mut Vec<LweCiphertext<Vec<u64>>>) {
    let orig = in_byte.clone();
    let n = orig.len();

    for i in 0..n {
        let mut acc = orig[(i - 1) % n].clone();
        lwe_ciphertext_add_assign(&mut acc, &orig[(i - 2) % n]);
        lwe_ciphertext_add_assign(&mut acc, &orig[(i - 7) % n]);
        in_byte[i] = acc;
    }
}

fn f1(in_byte: &mut Vec<LweCiphertext<Vec<u64>>>) {
    let orig = in_byte.clone();
    let n = orig.len();

    for i in 0..n {
        let mut acc = orig[(i - 3) % n].clone();
        lwe_ciphertext_add_assign(&mut acc, &orig[(i - 4) % n]);
        lwe_ciphertext_add_assign(&mut acc, &orig[(i - 6) % n]);
        in_byte[i] = acc;
    }
}

fn byte_xor(
    in_byte: &mut Vec<LweCiphertext<Vec<u64>>>,
    in_byte_other: &Vec<LweCiphertext<Vec<u64>>>,
) {
    for (result, other) in izip!(in_byte.iter_mut(), in_byte_other.iter()) {
        lwe_ciphertext_add_assign(result, other);
    }
}

fn mod_8bit_add_plain(
    input: &mut Vec<LweCiphertext<Vec<u64>>>,
    mut rd_keyed_lut: Vec<GlweCiphertext<Vec<u64>>>,
    fft_bsk: FourierLweBootstrapKeyView,
    fft_ksk: &FourierGlweKeyswitchKey<ABox<[c64]>>,
    auto_keys: &HashMap<usize, AutomorphKey<ABox<[c64]>>>,
    ss_key: FourierGgswCiphertextListView,
    ggsw_base_log: DecompositionBaseLog,
    ggsw_level: DecompositionLevelCount,
    log_lut_count: LutCountLog,
) {
    let glwe_size = fft_bsk.glwe_size();
    let polynomial_size = fft_bsk.polynomial_size();
    let ciphertext_modulus = input[0].ciphertext_modulus();
    let lwe_size = LweSize(769);
    let mut he_state_ks = vec![LweCiphertext::new(0u64, lwe_size, ciphertext_modulus); input.len()];
    for (lwe, mut lwe_ks) in input.iter().zip(he_state_ks.iter_mut()) {
        keyswitch_lwe_ciphertext_by_glwe_keyswitch(&lwe, &mut lwe_ks, &fft_ksk);
    }

    let ciphertext_count = LweCiphertextCount(input.len());

    let mut vec_glev = vec![
        GlweCiphertextList::new(
            0,
            glwe_size,
            polynomial_size,
            GlweCiphertextCount(ggsw_level.0),
            ciphertext_modulus,
        );
        BYTESIZE
    ];
    for (input_bit, glev) in he_state_ks.iter().zip(vec_glev.iter_mut()) {
        let glev_mut_view = GlweCiphertextListMutView::from_container(
            glev.as_mut(),
            glwe_size,
            polynomial_size,
            ciphertext_modulus,
        );

        lwe_msb_bit_to_glev_by_trace_with_preprocessing(
            input_bit.as_view(),
            glev_mut_view,
            fft_bsk,
            &auto_keys,
            ggsw_base_log,
            ggsw_level,
            log_lut_count,
        );
    }

    let mut ggsw_bit_list = GgswCiphertextList::new(
        0,
        glwe_size,
        polynomial_size,
        ggsw_base_log,
        ggsw_level,
        GgswCiphertextCount(vec_glev.len()),
        ciphertext_modulus,
    );
    for (mut ggsw, glev) in ggsw_bit_list.iter_mut().zip(vec_glev.iter()) {
        switch_scheme(&glev, &mut ggsw, ss_key);
    }

    let mut fourier_ggsw_bit_list = FourierGgswCiphertextList::new(
        vec![
            c64::default();
            BYTESIZE
                * polynomial_size.to_fourier_polynomial_size().0
                * glwe_size.0
                * glwe_size.0
                * ggsw_level.0
        ],
        BYTESIZE,
        glwe_size,
        polynomial_size,
        ggsw_base_log,
        ggsw_level,
    );
    for (mut fourier_ggsw, ggsw) in fourier_ggsw_bit_list
        .as_mut_view()
        .into_ggsw_iter()
        .zip(ggsw_bit_list.iter())
    {
        convert_standard_ggsw_ciphertext_to_fourier(&ggsw, &mut fourier_ggsw);
    }
    let mut output =
        LweCiphertextList::new(0u64, LweSize(2049), ciphertext_count, ciphertext_modulus);
    evaluate_8_to_8_cipher_lut(
        fourier_ggsw_bit_list.as_mut_view(),
        &mut output.as_mut_view(),
        &mut rd_keyed_lut,
    );
    for (out, o) in output.as_view().iter().zip(input.iter_mut()) {
        o.as_mut().copy_from_slice(out.as_ref());
    }
}

fn evaluate_8_to_8_cipher_lut(
    fourier_ggsw_bit_list: FourierGgswCiphertextListMutView,
    output: &mut LweCiphertextListMutView<u64>,
    cipher_lut: &mut Vec<GlweCiphertext<Vec<u64>>>,
) {
    // println!("glwe_size {}",glwe_size.0);
    let polynomial_size = fourier_ggsw_bit_list.polynomial_size();
    let num_par_lut = polynomial_size.0 / (1 << BYTESIZE);
    let num_accumulator = if BYTESIZE % num_par_lut == 0 {
        BYTESIZE / num_par_lut
    } else {
        BYTESIZE / num_par_lut + 1
    };
    for acc_idx in 0..num_accumulator {
        let mut accumulator = &mut cipher_lut[acc_idx];

        for (i, fourier_ggsw_bit) in fourier_ggsw_bit_list
            .as_view()
            .into_ggsw_iter()
            .into_iter()
            .enumerate()
        {
            let mut buf = accumulator.clone();
            glwe_ciphertext_monic_monomial_div_assign(&mut buf, MonomialDegree(1 << i));
            glwe_ciphertext_sub_assign(&mut buf, &accumulator);
            add_external_product_assign(&mut accumulator, &fourier_ggsw_bit, &buf);
        }

        for i in 0..num_par_lut {
            let bit_idx = acc_idx * num_par_lut + i;
            let mut lwe_out = output.get_mut(bit_idx);
            extract_lwe_sample_from_glwe_ciphertext(
                &accumulator,
                &mut lwe_out,
                MonomialDegree(i * (1 << BYTESIZE)),
            );
        }
    }
}

fn mod_8bit_add(
    input0: &mut Vec<LweCiphertext<Vec<u64>>>,
    input1: &Vec<LweCiphertext<Vec<u64>>>,
    rd_keyed_lut: Vec<PolynomialList<&[u64]>>,
    fft_bsk: FourierLweBootstrapKeyView,
    fft_ksk: &FourierGlweKeyswitchKey<ABox<[c64]>>,
    auto_keys: &HashMap<usize, AutomorphKey<ABox<[c64]>>>,
    ss_key: FourierGgswCiphertextListView,
    ggsw_base_log: DecompositionBaseLog,
    ggsw_level: DecompositionLevelCount,
    log_lut_count: LutCountLog,
    fft: Fft,
    stack: &mut ComputationBuffers,
) {
    let glwe_size = fft_bsk.glwe_size();
    let polynomial_size = fft_bsk.polynomial_size();
    let ciphertext_modulus = input0[0].ciphertext_modulus();
    let lwe_size = input0[0].lwe_size();
    let ciphertext_count = LweCiphertextCount(input0.len());

    let mut input0_ks =
        vec![LweCiphertext::new(0u64, LweSize(769), ciphertext_modulus); input0.len()];
    let mut input1_ks =
        vec![LweCiphertext::new(0u64, LweSize(769), ciphertext_modulus); input1.len()];

    for (lwe, mut lwe_ks) in input0.iter().zip(input0_ks.iter_mut()) {
        keyswitch_lwe_ciphertext_by_glwe_keyswitch(&lwe, &mut lwe_ks, &fft_ksk);
    }
    for (lwe, mut lwe_ks) in input1.iter().zip(input1_ks.iter_mut()) {
        keyswitch_lwe_ciphertext_by_glwe_keyswitch(&lwe, &mut lwe_ks, &fft_ksk);
    }

    let mut fourier_ggsw_bit_list = FourierGgswCiphertextList::new(
        vec![
            c64::default();
            BYTESIZE
                * polynomial_size.to_fourier_polynomial_size().0
                * glwe_size.0
                * glwe_size.0
                * ggsw_level.0
                * 2
        ],
        BYTESIZE * 2,
        glwe_size,
        polynomial_size,
        ggsw_base_log,
        ggsw_level,
    );

    let mut vec_glev = vec![
        GlweCiphertextList::new(
            0,
            glwe_size,
            polynomial_size,
            GlweCiphertextCount(ggsw_level.0),
            ciphertext_modulus,
        );
        BYTESIZE
    ];
    ///////////////////////////////////////////////////////
    for (input_bit, glev) in input0_ks.iter().zip(vec_glev.iter_mut()) {
        let glev_mut_view = GlweCiphertextListMutView::from_container(
            glev.as_mut(),
            glwe_size,
            polynomial_size,
            ciphertext_modulus,
        );

        lwe_msb_bit_to_glev_by_trace_with_preprocessing(
            input_bit.as_view(),
            glev_mut_view,
            fft_bsk,
            &auto_keys,
            ggsw_base_log,
            ggsw_level,
            log_lut_count,
        );
    }

    let mut ggsw_bit_list = GgswCiphertextList::new(
        0,
        glwe_size,
        polynomial_size,
        ggsw_base_log,
        ggsw_level,
        GgswCiphertextCount(vec_glev.len()),
        ciphertext_modulus,
    );
    for (mut ggsw, glev) in ggsw_bit_list.iter_mut().zip(vec_glev.iter()) {
        switch_scheme(&glev, &mut ggsw, ss_key);
    }

    for (mut fourier_ggsw, ggsw) in fourier_ggsw_bit_list
        .as_mut_view()
        .into_ggsw_iter()
        .take(BYTESIZE)
        .zip(ggsw_bit_list.iter())
    {
        convert_standard_ggsw_ciphertext_to_fourier(&ggsw, &mut fourier_ggsw);
    }
    ///////////////////////////////////////////////////////

    for (input_bit, glev) in input1_ks.iter().zip(vec_glev.iter_mut()) {
        let glev_mut_view = GlweCiphertextListMutView::from_container(
            glev.as_mut(),
            glwe_size,
            polynomial_size,
            ciphertext_modulus,
        );

        lwe_msb_bit_to_glev_by_trace_with_preprocessing(
            input_bit.as_view(),
            glev_mut_view,
            fft_bsk,
            &auto_keys,
            ggsw_base_log,
            ggsw_level,
            log_lut_count,
        );
    }

    let mut ggsw_bit_list = GgswCiphertextList::new(
        0,
        glwe_size,
        polynomial_size,
        ggsw_base_log,
        ggsw_level,
        GgswCiphertextCount(vec_glev.len()),
        ciphertext_modulus,
    );
    for (mut ggsw, glev) in ggsw_bit_list.iter_mut().zip(vec_glev.iter()) {
        switch_scheme(&glev, &mut ggsw, ss_key);
    }

    for (mut fourier_ggsw, ggsw) in fourier_ggsw_bit_list
        .as_mut_view()
        .into_ggsw_iter()
        .skip(BYTESIZE)
        .zip(ggsw_bit_list.iter())
    {
        convert_standard_ggsw_ciphertext_to_fourier(&ggsw, &mut fourier_ggsw);
    }

    let mut output = LweCiphertextList::new(0u64, lwe_size, ciphertext_count, ciphertext_modulus);
    for (i, out) in output.as_mut_view().iter_mut().enumerate() {
        vertical_packing(
            rd_keyed_lut[i],
            out,
            fourier_ggsw_bit_list.as_view(),
            fft.as_view(),
            stack.stack(),
        );
    }
    for (out, o) in output.as_view().iter().zip(input0.iter_mut()) {
        o.as_mut().copy_from_slice(out.as_ref());
    }
}

fn encrypt_a_byte(
    byte: u8,
    lwe_sk: &LweSecretKey<&[u64]>,
    lwe_modular_std_dev: StandardDev,
    ciphertext_modulus: CiphertextModulus<u64>,
    encryption_generator: &mut EncryptionRandomGenerator<ActivatedRandomGenerator>,
) -> Vec<LweCiphertext<Vec<u64>>> {
    let mut res = vec![];
    for i in 0..BYTESIZE {
        let bit = (byte >> i) & 1;
        let ct = allocate_and_encrypt_new_lwe_ciphertext(
            lwe_sk,
            Plaintext((bit as u64) << 63),
            lwe_modular_std_dev,
            ciphertext_modulus,
            encryption_generator,
        );
        res.push(ct);
    }
    res
}

fn get_round_keys(
    plain_lut: [u8; 256],
    polynomial_size: PolynomialSize,
    glwe_dimension: GlweDimension,
    ciphertext_modulus: CiphertextModulus<u64>,
) -> Vec<GlweCiphertext<Vec<u64>>> {
    //16 * 2 accumulator
    let mut he_lut: Vec<Vec<GlweCiphertext<Vec<u64>>>> = Vec::new();
    let num_accumulator = 2;
    let log_scale = 63;
    let num_par_lut = 4;

    let mut temp_vec: Vec<GlweCiphertext<Vec<u64>>> = Vec::new();
    for acc_idx in 0..num_accumulator {
        let accumulator = (0..polynomial_size.0)
            .map(|i| {
                let lut_idx = acc_idx * num_par_lut + i / (1 << BYTESIZE);
                (((plain_lut[i % (1 << BYTESIZE)] & (1 << lut_idx)) as usize)
                    << (log_scale - lut_idx))
                    .cast_into()
            })
            .collect::<Vec<u64>>();
        let accumulator_plaintext = PlaintextList::from_container(accumulator);
        let accumulator: GlweCiphertext<Vec<u64>> =
            allocate_and_trivially_encrypt_new_glwe_ciphertext(
                glwe_dimension.to_glwe_size(),
                &accumulator_plaintext,
                ciphertext_modulus,
            );
        temp_vec.push(accumulator);
    }
    temp_vec
}

fn get_add_lut(
    polynomial_size: PolynomialSize,
    glwe_dimension: GlweDimension,
    ciphertext_modulus: CiphertextModulus<u64>,
) -> Vec<PolynomialList<Vec<u64>>> {
    let mut result = Vec::new();
    let num_lut_in_vp = (1 << LUT_INPUT_SIZE) / polynomial_size.0;
    for _ in 0..8 {
        result.push(PolynomialList::new(
            0u64,
            polynomial_size,
            PolynomialCount(num_lut_in_vp),
        ));
    }
    result
}
