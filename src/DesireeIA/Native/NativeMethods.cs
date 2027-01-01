// DesireeIA
// Copyright (c) 2026 Passaro Francesco Paolo
// Licensed under the MIT License - see LICENSE.

using System.Runtime.InteropServices;

namespace DesireeIA.Native;

internal static class NativeMethods
{
    private const string Lib = "DesireeIALocaleEngine";

    // Runs before the first native call. The resolver is installed only where it has something to choose.
    static NativeMethods()
    {
        if (!AmdGpu.Present())
            return;
        try
        {
            NativeLibrary.SetDllImportResolver(typeof(NativeMethods).Assembly, AmdGpu.Resolve);
        }
        catch (InvalidOperationException)
        {
            // The application installed its own resolver: that one decides.
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct HwInfo
    {
        public int CpuThreads;
        public int CpuHasAvx;
        public int CpuHasAvx2;
        public int CpuHasAvx512;
        public int CpuHasNeon;
        public int CudaDeviceCount;
        public int CudaTotalMb;
        public ulong RamTotalMb;
        public ulong RamFreeMb;
        public int HasMetal;
        public int HasVulkan;
        public int IntelGpuCount;
        public int AxeleraDeviceCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct Plan
    {
        public int Backend;
        public int Format;
        public int DenseQuant;
        public int ExpertQuant;
        public int NThreads;
        public ulong RamBudgetMb;
        public int ExpertCacheCount;
        public int ExpertPrefetchEnabled;
        public int KvCompressionEnabled;
        public int ExpertPinEnabled;
        public int ExpertPrefetchDepth;
        public int BatchUnionEnabled;
        public int DualSsdEnabled;
        // Mirrors desireeia_plan.ssd_tier_mode / .ssd_tier_cache_mb. Field
        // order and types must stay identical to the C struct in abi.h:
        // this is a sequential-layout blit, not a marshalled conversion, so
        // a mismatch here corrupts memory rather than failing loudly.
        public int SsdTierMode;
        public ulong SsdTierCacheMb;
    }

    internal enum SsdTierModeNative : int
    {
        Off = 0,
        Auto = 1,
        Always = 2
    }

    internal enum Backend : int
    {
        Cpu = 1,
        Cuda = 2,
        Metal = 3,
        Vulkan = 4,
        Intel = 5,
        Axelera = 6
    }

    internal enum Format : int
    {
        Unknown = 0,
        Gguf = 1,
        Safetensors = 2
    }

    internal enum Quant : int
    {
        F32 = 0,
        F16 = 1,
        Q4_0 = 2,
        Q4_1 = 3,
        Q8_0 = 4,
        Q4K = 5,
        Q5K = 6,
        Q6K = 7
    }

    internal enum Error : int
    {
        Ok = 0,
        InvalidArg = -1,
        NotSupported = -2,
        Io = -3,
        Parse = -4,
        NoMem = -5,
        Undefined = -6,
        Cancelled = -7
    }

    /// <summary>Interface version this wrapper is written for (DESIREEIA_ABI_VERSION).</summary>
    internal const int AbiVersion = 3;

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void ProgressCallback(ulong done, ulong total, IntPtr user);

    [StructLayout(LayoutKind.Sequential)]
    internal struct GpuInfoNative
    {
        [MarshalAs(UnmanagedType.ByValArray, SizeConst = 256)]
        public byte[] Name;
        public ulong TotalBytes;
        public ulong FreeBytes;
        public int CcMajor;
        public int CcMinor;
        public int Multiprocessors;
        public int Reserved;
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int desireeia_abi_version();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint desireeia_last_error(IntPtr ctx, byte[]? buf, nuint bufSize);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_cancel(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_progress_callback(IntPtr ctx, ProgressCallback? cb, IntPtr user);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern int desireeia_gpu_count();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_probe_gpu(int index, out GpuInfoNative info);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_reserve_context(IntPtr ctx, nuint nPositions);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_trim_cache(IntPtr ctx);

    /// <summary>Text of the last native error (the context's, else the calling thread's).</summary>
    internal static string LastError(IntPtr ctx)
    {
        try
        {
            var n = desireeia_last_error(ctx, null, 0);
            if (n == 0) return "";
            var buf = new byte[(int)n + 1];
            desireeia_last_error(ctx, buf, (nuint)buf.Length);
            return System.Text.Encoding.UTF8.GetString(buf, 0, (int)n);
        }
        catch (EntryPointNotFoundException)
        {
            return "";
        }
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    internal delegate void LogCallback(int level, IntPtr msg, IntPtr user);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr desireeia_version();

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void desireeia_set_logger(LogCallback cb, IntPtr user);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_probe_hw(out HwInfo info);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_make_plan(in HwInfo hw,
                                                  [MarshalAs(UnmanagedType.LPUTF8Str)] string? modelPath,
                                                  IntPtr overridePlan,
                                                  out Plan plan);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_create([MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
                                               in Plan plan,
                                               LogCallback? cb,
                                               IntPtr user,
                                               out IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_destroy(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_predict(IntPtr ctx, int[] tokens, nuint nTokens, out int outToken);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_next_token(IntPtr ctx, out int outToken);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint desireeia_context_size(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern uint desireeia_context_length_trained(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_session_reset(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_session_reuse(IntPtr ctx, int mode);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern nuint desireeia_last_reused_tokens(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_session_save(IntPtr ctx,
                                                     [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
                                                     nuint nPrefix);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_session_load(IntPtr ctx,
                                                     [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
                                                     out nuint outTokens);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_session_save_mem(IntPtr ctx, nuint nPrefix, byte[]? output,
                                                         nuint capacity, out nuint outSize);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_session_load_mem(IntPtr ctx, byte[] data, nuint size,
                                                         out nuint outTokens);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_tokenize(IntPtr ctx,
                                                 [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
                                                 int addBos,
                                                 int[]? outIds,
                                                 nuint maxIds,
                                                 out nuint outCount);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_token_piece(IntPtr ctx, int id, byte[] outBuf, nuint bufSize);

    // BERT (encoder-only): per-token embedding, same query-size convention as
    // desireeia_tokenize (outEmbd=null to query outLen/outEmbdDim).
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_embed(IntPtr ctx,
                                              int[] tokens,
                                              nuint nTokens,
                                              float[]? outEmbd,
                                              nuint outCapacity,
                                              out nuint outLen,
                                              out uint outEmbdDim);

    // Decision models (interface 6): JSON request in, JSON answers out. Same
    // query-size convention as desireeia_embed: outJson=null with
    // outCapacity=0 fills only outLen (bytes, without the terminator); the
    // buffer needs outLen + 1 bytes.
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_decide(IntPtr ctx,
                                               [MarshalAs(UnmanagedType.LPUTF8Str)] string requestJson,
                                               byte[]? outJson,
                                               nuint outCapacity,
                                               out nuint outLen);

    // which: 0=BOS 1=EOS 2=UNK 3=PAD (desireeia_special_token in abi.h).
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_special_token_id(IntPtr ctx, int which, out int outId);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_is_eog_token(IntPtr ctx, int id, out int outIsEog);

    /// <summary>Corresponds to desireeia_sampling in abi.h (sequential layout).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct Sampling
    {
        public float Temperature;
        public int TopK;
        public float TopP;
        public float PenaltyRepeat;
        public float PenaltyFreq;
        public float PenaltyPresent;
        public int PenaltyLastN;
        public uint Seed;
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_sampling(IntPtr ctx, in Sampling parameters);

    // tool_names is an array of NUL-terminated UTF-8 strings (IntPtr each).
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_tool_constraint(IntPtr ctx, byte[]? openTag, byte[]? closeTag,
        IntPtr[]? toolNames, nuint nTools);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_json_schema(IntPtr ctx, byte[]? schemaJson);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_speculation(IntPtr ctx, int maxDraft);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_speculation_info(IntPtr ctx, out ulong rounds, out ulong proposed, out ulong accepted);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_score_tokens(IntPtr ctx, int[] tokens, nuint nTokens, nuint fromIndex,
        float[] outLogprob, float[]? outEntropy);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_logit_bias(IntPtr ctx, int[]? tokenIds, float[]? bias, nuint n);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_sampling(IntPtr ctx, out Sampling outParams);

    /// <summary>Corresponds to desireeia_sampling_ext in abi.h (ABI 4).</summary>
    [StructLayout(LayoutKind.Sequential)]
    internal struct SamplingExt
    {
        public float MinP;
        public float DryMultiplier;
        public float DryBase;
        public int DryAllowedLength;
        public int DryLastN;
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_sampling_ext(IntPtr ctx, in SamplingExt parameters);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_sampling_ext(IntPtr ctx, out SamplingExt outParams);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_reasoning_budget(IntPtr ctx, int maxTokens, byte[]? openTag, byte[]? closeTag);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_confidence_tracking(IntPtr ctx, int enabled);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_token_stats(IntPtr ctx, out float logprob, out float entropy, out float maxProb);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_top_candidates(IntPtr ctx, int k);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_top_candidates(IntPtr ctx, [Out] int[] ids, [Out] float[] logprobs, int capacity, out int n);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_prefix_cache(IntPtr ctx, ulong budgetBytes, int minTokens);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_prefix_cache_info(IntPtr ctx, out ulong bytes, out int entries, out ulong hits, out ulong restoredTokens);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_save_prefix_cache(IntPtr ctx, [MarshalAs(UnmanagedType.LPUTF8Str)] string dir, out int written);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_load_prefix_cache(IntPtr ctx, [MarshalAs(UnmanagedType.LPUTF8Str)] string dir, out int loaded);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_attention_probe(IntPtr ctx, int enabled);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_attention_shape(IntPtr ctx, out int layers, out int heads, out int positions, out int total);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_get_attention(IntPtr ctx, int layer, int head, [Out] float[] weights, int capacity, out int n);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_load_lora_adapter(IntPtr ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string loraGgufPath, float scale);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_clear_lora_adapters(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_load_prerouter(IntPtr ctx,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_clear_prerouter(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_set_prerouter_heuristic(IntPtr ctx, int enabled);

    // string[] with ArraySubType=LPUTF8Str isn't supported marshaling on
    // this runtime ("Invalid managed/unmanaged type combination"): string
    // arrays are passed as IntPtr[] to manually allocated UTF-8 pointers
    // (see LocalModel.ApplyChatTemplate, which builds and frees them).
    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_apply_chat_template_json(IntPtr ctx, byte[] messagesJson, byte[]? toolsJson,
        int addAssistant, byte[]? outBuf, nuint bufSize, out nuint outLen);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_apply_chat_template(
        IntPtr ctx,
        IntPtr[] roles,
        IntPtr[] contents,
        nuint nMessages,
        int addAssistant,
        byte[]? outBuf,
        nuint bufSize,
        out nuint outLen);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void desireeia_profile_dump(byte[] outBuf, nuint bufSize);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void desireeia_profile_reset();

    // ============================================================
    // Vision Module - P/Invoke Declarations
    // ============================================================

    [StructLayout(LayoutKind.Sequential)]
    internal struct VisionImage
    {
        public uint Width;
        public uint Height;
        public uint Channels;
        public IntPtr Data;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal struct VisionConfig
    {
        public int EmbeddingDim;
        public int PatchSize;
        public int ImageSize;
        public int NumHeads;
        public int NumLayers;
        public int ProjectionDim;
        public int HasEncoder;
    }

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_load_image(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int expectedChannels,
        out VisionImage outImage);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void desireeia_free_image(ref VisionImage image);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern IntPtr desireeia_vision_create(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string modelPath,
        LogCallback? cb,
        IntPtr user);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void desireeia_vision_destroy(IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_vision_get_config(IntPtr ctx, out VisionConfig outConfig);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_vision_encode(
        IntPtr ctx,
        in VisionImage image,
        float[]? outEmbd,
        nuint outCapacity,
        out nuint outLen,
        out uint outDim);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_vision_preprocess(
        in VisionImage input,
        int targetSize,
        float[]? outPixels,
        nuint outCapacity,
        out nuint outLen);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_has_vision(IntPtr ctx, out int outHas);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_vision_token_count(IntPtr ctx, out int outCount);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_vision_image_token(IntPtr ctx, out int outId);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_vision_encode_ctx(
        IntPtr ctx,
        in VisionImage image,
        float[]? outEmbd,
        nuint outCapacity,
        out nuint outLen,
        out uint outDim);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_predict_image(
        IntPtr ctx,
        int[] tokens,
        nuint nTokens,
        float[] embd,
        nuint nEmbd,
        int imageToken,
        out int outToken);

    // ---- context memory (on-board RAG over SSD, see abi.h) ----------------
    // char* arguments are NUL-terminated UTF-8 byte arrays; results come back
    // as engine-allocated UTF-8 JSON released with desireeia_memory_free_string.

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_open(byte[] rootDir, double ttlSeconds, out IntPtr mem);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_close(IntPtr mem);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_set_embedder(IntPtr mem, IntPtr ctx);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern void desireeia_memory_free_string(IntPtr s);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_put_file(IntPtr mem, byte[] session, byte[] name, byte[] path, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_put_text(IntPtr mem, byte[] session, byte[] name, byte[] text, nuint textLen, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_append(IntPtr mem, byte[] session, byte[] name, byte[] text, nuint textLen, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_read(IntPtr mem, byte[] session, byte[] handle, uint offset, uint limit, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_search(IntPtr mem, byte[] session, byte[] query, byte[]? handle, uint k, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_list(IntPtr mem, byte[] session, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_replace_lines(IntPtr mem, byte[] session, byte[] handle, uint first, uint last,
        byte[] text, nuint textLen, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_export(IntPtr mem, byte[] session, byte[] handle, byte[] path, out IntPtr json);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_touch(IntPtr mem, byte[] session);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_drop_session(IntPtr mem, byte[] session);

    [DllImport(Lib, CallingConvention = CallingConvention.Cdecl)]
    internal static extern Error desireeia_memory_sweep(IntPtr mem, out int removed);
}
