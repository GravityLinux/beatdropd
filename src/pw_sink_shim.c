// SPDX-License-Identifier: GPL-2.0-or-later
/*
 * Minimal C11 PipeWire Audio/Sink bridge for `beatdropd --pipewire-sink`.
 *
 * Exposes a native "Built-in Speakers" PipeWire sink (`media.class = Audio/Sink`,
 * 48 kHz stereo F32_LE), forwards desktop `channelVolumes` / `mute` as Apple-style
 * perceptual `mvsc` (0..1) while suppressing PipeWire soft-volume double-scaling,
 * and delivers audio chunks to Rust via `beatdrop_pw_audio_cb`.
 */

#define _GNU_SOURCE
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <pipewire/pipewire.h>
#include <spa/param/audio/format-utils.h>
#include <spa/param/props.h>
#include <spa/pod/builder.h>
#include <spa/pod/parser.h>

typedef void (*beatdrop_pw_audio_cb)(void *userdata,
                                     const float *interleaved_stereo,
                                     uint32_t frames,
                                     float mvsc,
                                     bool active,
                                     bool muted);

struct beatdrop_pw_ctx {
    struct pw_main_loop *loop;
    struct pw_stream *stream;
    struct spa_hook stream_listener;
    beatdrop_pw_audio_cb cb;
    void *userdata;
    uint32_t sample_rate;
    uint32_t period_frames;
    float mvsc;
    bool muted;
    bool active;
    bool updating_soft_vol;
};

static void on_signal(void *data, int signal_number)
{
    struct beatdrop_pw_ctx *ctx = data;
    (void)signal_number;
    pw_main_loop_quit(ctx->loop);
}

static void on_state_changed(void *data,
                             enum pw_stream_state old_state,
                             enum pw_stream_state state,
                             const char *error)
{
    struct beatdrop_pw_ctx *ctx = data;
    (void)old_state;
    ctx->active = (state == PW_STREAM_STATE_STREAMING);
    if (!ctx->active && ctx->cb) {
        ctx->cb(ctx->userdata, NULL, 0, ctx->mvsc, false, ctx->muted);
    }
    if (state == PW_STREAM_STATE_ERROR) {
        fprintf(stderr, "beatdropd-pw: stream error: %s\n", error ? error : "unknown");
        pw_main_loop_quit(ctx->loop);
    }
}

static void reset_soft_volume_to_unity(struct beatdrop_pw_ctx *ctx)
{
    uint8_t buf[256];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(buf, sizeof(buf));
    const float unity[2] = { 1.0f, 1.0f };
    const struct spa_pod *params[1];

    if (ctx->updating_soft_vol || !ctx->stream)
        return;

    ctx->updating_soft_vol = true;
    params[0] = spa_pod_builder_add_object(
        &b,
        SPA_TYPE_OBJECT_Props, SPA_PARAM_Props,
        SPA_PROP_softMute, SPA_POD_Bool(false),
        SPA_PROP_softVolumes, SPA_POD_Array(sizeof(float), SPA_TYPE_Float, 2, unity));
    pw_stream_update_params(ctx->stream, params, 1);
    ctx->updating_soft_vol = false;
}

static void on_param_changed(void *data, uint32_t id, const struct spa_pod *param)
{
    struct beatdrop_pw_ctx *ctx = data;
    if (!param || id != SPA_PARAM_Props)
        return;

    const struct spa_pod_prop *prop;
    const struct spa_pod_object *obj = (const struct spa_pod_object *)param;
    bool saw_vol = false;
    bool soft_needs_unity = false;
    float linear_cubic = -1.0f;

    SPA_POD_OBJECT_FOREACH(obj, prop) {
        if (prop->key == SPA_PROP_mute) {
            bool m = false;
            if (spa_pod_get_bool(&prop->value, &m) == 0)
                ctx->muted = m;
        } else if (prop->key == SPA_PROP_channelVolumes) {
            uint32_t n = 0;
            const float *vols = spa_pod_get_array(&prop->value, &n);
            if (vols && n > 0) {
                float sum = 0.0f;
                for (uint32_t i = 0; i < n; i++) {
                    float v = vols[i];
                    if (isfinite(v) && v >= 0.0f)
                        sum += v;
                }
                linear_cubic = sum / (float)n;
                saw_vol = true;
            }
        } else if (prop->key == SPA_PROP_volume && !saw_vol) {
            float v = 1.0f;
            if (spa_pod_get_float(&prop->value, &v) == 0 && isfinite(v) && v >= 0.0f) {
                linear_cubic = v;
                saw_vol = true;
            }
        } else if (prop->key == SPA_PROP_softVolumes) {
            uint32_t n = 0;
            const float *sv = spa_pod_get_array(&prop->value, &n);
            if (sv && n > 0) {
                for (uint32_t i = 0; i < n; i++) {
                    if (fabsf(sv[i] - 1.0f) > 1e-3f)
                        soft_needs_unity = true;
                }
            }
        } else if (prop->key == SPA_PROP_softMute) {
            bool sm = false;
            if (spa_pod_get_bool(&prop->value, &sm) == 0 && sm)
                soft_needs_unity = true;
        }
    }

    if (saw_vol) {
        /* PipeWire desktop sliders use cubic scaling (gain = slider^3). */
        float slider = cbrtf(linear_cubic);
        if (!isfinite(slider) || slider < 0.0f)
            slider = 0.0f;
        if (slider > 1.0f)
            slider = 1.0f;
        ctx->mvsc = slider;
    }

    if (soft_needs_unity)
        reset_soft_volume_to_unity(ctx);
}

static void on_process(void *data)
{
    struct beatdrop_pw_ctx *ctx = data;
    struct pw_buffer *b = pw_stream_dequeue_buffer(ctx->stream);
    if (!b)
        return;

    struct spa_buffer *buf = b->buffer;
    if (buf->n_datas > 0 && buf->datas[0].data && buf->datas[0].chunk) {
        const struct spa_chunk *chunk = buf->datas[0].chunk;
        const uint32_t maxsize = buf->datas[0].maxsize;
        const uint32_t stride = 2 * sizeof(float);
        if (chunk->offset <= maxsize && chunk->size <= maxsize - chunk->offset) {
            uint32_t n_frames = chunk->size / stride;
            const uint8_t *base = (const uint8_t *)buf->datas[0].data + chunk->offset;
            if (n_frames > 0 && ctx->cb) {
                ctx->cb(ctx->userdata,
                        (const float *)base,
                        n_frames,
                        ctx->mvsc,
                        true,
                        ctx->muted);
            }
        }
    }

    pw_stream_queue_buffer(ctx->stream, b);
}

static const struct pw_stream_events stream_events = {
    PW_VERSION_STREAM_EVENTS,
    .state_changed = on_state_changed,
    .param_changed = on_param_changed,
    .process = on_process,
};

int beatdrop_pw_run_sink(uint32_t sample_rate,
                         uint32_t period_frames,
                         float initial_mvsc,
                         beatdrop_pw_audio_cb cb,
                         void *userdata)
{
    int argc = 0;
    pw_init(&argc, NULL);

    struct beatdrop_pw_ctx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.cb = cb;
    ctx.userdata = userdata;
    ctx.sample_rate = sample_rate ? sample_rate : 48000;
    ctx.period_frames = period_frames ? period_frames : 256;
    ctx.mvsc = (isfinite(initial_mvsc) && initial_mvsc >= 0.0f && initial_mvsc <= 1.0f)
        ? initial_mvsc : 1.0f;

    ctx.loop = pw_main_loop_new(NULL);
    if (!ctx.loop) {
        pw_deinit();
        return -1;
    }

    pw_loop_add_signal(pw_main_loop_get_loop(ctx.loop), SIGINT, on_signal, &ctx);
    pw_loop_add_signal(pw_main_loop_get_loop(ctx.loop), SIGTERM, on_signal, &ctx);

    char latency_str[32];
    char rate_str[16];
    snprintf(latency_str, sizeof(latency_str), "%u/%u", ctx.period_frames, ctx.sample_rate);
    snprintf(rate_str, sizeof(rate_str), "%u", ctx.sample_rate);

    struct pw_properties *props = pw_properties_new(
        PW_KEY_MEDIA_TYPE, "Audio",
        PW_KEY_MEDIA_CATEGORY, "Playback",
        PW_KEY_MEDIA_ROLE, "Music",
        PW_KEY_MEDIA_CLASS, "Audio/Sink",
        PW_KEY_NODE_NAME, "beatdropd.speakers",
        PW_KEY_NODE_DESCRIPTION, "Built-in Speakers",
        PW_KEY_NODE_NICK, "Built-in Speakers",
        PW_KEY_DEVICE_ICON_NAME, "audio-speakers",
        PW_KEY_PRIORITY_SESSION, "1000",
        PW_KEY_PRIORITY_DRIVER, "1000",
        PW_KEY_NODE_LATENCY, latency_str,
        PW_KEY_AUDIO_RATE, rate_str,
        PW_KEY_AUDIO_CHANNELS, "2",
        "audio.position", "FL,FR",
        NULL);

    ctx.stream = pw_stream_new_simple(
        pw_main_loop_get_loop(ctx.loop),
        "Built-in Speakers",
        props,
        &stream_events,
        &ctx);
    if (!ctx.stream) {
        pw_main_loop_destroy(ctx.loop);
        pw_deinit();
        return -2;
    }

    uint8_t pod_buf[1024];
    struct spa_pod_builder b = SPA_POD_BUILDER_INIT(pod_buf, sizeof(pod_buf));
    struct spa_audio_info_raw info = SPA_AUDIO_INFO_RAW_INIT(
        .format = SPA_AUDIO_FORMAT_F32,
        .rate = ctx.sample_rate,
        .channels = 2,
        .position = { SPA_AUDIO_CHANNEL_FL, SPA_AUDIO_CHANNEL_FR });
    const struct spa_pod *params[1];
    params[0] = spa_format_audio_raw_build(&b, SPA_PARAM_EnumFormat, &info);

    int ret = pw_stream_connect(
        ctx.stream,
        PW_DIRECTION_INPUT,
        PW_ID_ANY,
        PW_STREAM_FLAG_MAP_BUFFERS | PW_STREAM_FLAG_RT_PROCESS,
        params,
        1);
    if (ret < 0) {
        fprintf(stderr, "beatdropd-pw: pw_stream_connect failed: %d\n", ret);
        pw_stream_destroy(ctx.stream);
        pw_main_loop_destroy(ctx.loop);
        pw_deinit();
        return ret;
    }

    reset_soft_volume_to_unity(&ctx);
    pw_main_loop_run(ctx.loop);

    pw_stream_destroy(ctx.stream);
    pw_main_loop_destroy(ctx.loop);
    pw_deinit();
    return 0;
}
