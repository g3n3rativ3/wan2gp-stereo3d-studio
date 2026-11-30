/* Stereo 3D Studio: what both viewers share (picture viewer: gsplat.js, video player: Spark / three.js).
 *
 * - the stereo rig, with the same formulas as stereo/render.py (parallel eyes, zero-parallax "screen" plane obtained by a
 *   horizontal image shift, depth budget in % of the image width, slight zoom that hides the uncovered edges);
 * - a WebGL2 compositor that turns the left / right eye renders (any canvas) into the displayed picture: red / cyan
 *   anaglyph (same matrices as stereo/anaglyph.py), side by side (parallel or cross-eyed);
 * - the 3D settings controls, kept in sync with the plugin (GET / POST api/settings) so that exports look like the preview.
 */
(function () {
    'use strict';

    const METHODS = [
        ['dubois', 'Dubois (best colours)'],
        ['half_color', 'Half colour'],
        ['optimized', 'Optimized (no red rivalry)'],
        ['color', 'Full colour'],
        ['gray', 'Grey'],
    ];
    const DISPLAYS = [
        ['anaglyph', 'Anaglyph red / cyan'],
        ['sbs', 'Side by side (parallel / VR)'],
        ['sbs_cross', 'Side by side (cross-eyed)'],
        ['mono', 'Mono (2D)'],
    ];
    const DEFAULTS = { display: 'anaglyph', strength: 3.0, screen: 25, method: 'dubois', swap: false, fill_edges: true };

    // ----- stereo rig (mirror of stereo/render.py: stereo_rig) -----
    function computeRig(depthRange, fx, width, settings) {
        let near = Math.max(Number(depthRange?.[0]) || 1, 1e-4);
        let far = Math.max(Number(depthRange?.[1]) || near * 10, near * 1.02);
        const invNear = 1 / near, invFar = 1 / far;
        const budget = Math.max(0, Number(settings.strength) || 0) / 100;
        const baseline = budget * width / (fx * Math.max(invNear - invFar, 1e-9));
        const t = Math.min(1, Math.max(0, (Number(settings.screen) || 0) / 100));
        const invC = (1 - t) * invNear + t * invFar;
        const shift = fx * baseline * invC / 2;
        let zoom = 1;
        if (settings.fill_edges && baseline > 0) {
            let exposure = fx * baseline / 2 * Math.max(invNear - invC, invC, 0);
            exposure = Math.min(exposure, width * 0.2);
            zoom = width / Math.max(width - 2 * exposure, 1);
        }
        return { baseline, convergence: 1 / Math.max(invC, 1e-9), shiftPx: shift, shiftUv: shift / width, zoom };
    }

    // ----- compositor -----
    const VERTEX = `#version 300 es
in vec2 aPos; out vec2 vUv;
void main() { vUv = aPos * 0.5 + 0.5; gl_Position = vec4(aPos, 0.0, 1.0); }`;
    const FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D uL; uniform sampler2D uR;
uniform int uMode;      // 0 anaglyph, 1 side by side, 2 side by side cross-eyed
uniform int uMethod;    // 0 dubois, 1 half colour, 2 optimized, 3 colour, 4 grey
uniform bool uSwap;
uniform float uShift;   // horizontal image shift of each eye, in eye-picture widths (screen plane)
uniform float uZoom;
uniform vec3 uBg;       // background, sRGB
in vec2 vUv; out vec4 outColor;
vec3 toLinear(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c)); }
vec3 toSrgb(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c)); }
vec3 eye(sampler2D t, vec2 uv, float shift) {
    vec2 p = vec2(0.5) + (uv - vec2(0.5)) / uZoom;
    p.x += shift;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) return uBg;
    vec4 c = texture(t, p);               // premultiplied (UNPACK_PREMULTIPLY_ALPHA)
    return c.rgb + uBg * (1.0 - c.a);
}
const vec3 LUMA = vec3(0.299, 0.587, 0.114);
void main() {
    if (uMode == 0) {
        vec3 l = eye(uL, vUv, uShift), r = eye(uR, vUv, -uShift);
        if (uSwap) { vec3 s = l; l = r; r = s; }
        vec3 o;
        if (uMethod == 0) {
            mat3 ml = mat3(0.437, -0.062, -0.048,  0.449, -0.062, -0.050,  0.164, -0.024, -0.017);   // column-major
            mat3 mr = mat3(-0.011, 0.377, -0.026,  -0.032, 0.761, -0.093,  -0.007, 0.009, 1.234);
            o = toSrgb(clamp(ml * toLinear(l), 0.0, 1.0) + clamp(mr * toLinear(r), 0.0, 1.0));
        } else if (uMethod == 4) {
            float gl = dot(l, LUMA), gr = dot(r, LUMA); o = vec3(gl, gr, gr);
        } else {
            float red = uMethod == 1 ? dot(l, LUMA) : (uMethod == 2 ? 0.7 * l.g + 0.3 * l.b : l.r);
            o = vec3(red, r.g, r.b);
        }
        outColor = vec4(clamp(o, 0.0, 1.0), 1.0);
    } else {
        bool second = vUv.x >= 0.5;
        vec2 uv = vec2(second ? vUv.x * 2.0 - 1.0 : vUv.x * 2.0, vUv.y);
        bool rightEye = (uMode == 2) ? !second : second;
        outColor = vec4(rightEye ? eye(uR, uv, -uShift) : eye(uL, uv, uShift), 1.0);
    }
}`;

    class Compositor {
        constructor(canvas) {
            this.canvas = canvas;
            const gl = canvas.getContext('webgl2', { alpha: false, antialias: false, premultipliedAlpha: false, preserveDrawingBuffer: true });
            if (!gl) throw new Error('WebGL2 is needed for the stereo preview');
            this.gl = gl;
            const compile = (type, source) => {
                const shader = gl.createShader(type);
                gl.shaderSource(shader, source);
                gl.compileShader(shader);
                if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
                return shader;
            };
            const program = gl.createProgram();
            gl.attachShader(program, compile(gl.VERTEX_SHADER, VERTEX));
            gl.attachShader(program, compile(gl.FRAGMENT_SHADER, FRAGMENT));
            gl.bindAttribLocation(program, 0, 'aPos');
            gl.linkProgram(program);
            if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
            this.program = program;
            this.uniforms = {};
            for (const name of ['uL', 'uR', 'uMode', 'uMethod', 'uSwap', 'uShift', 'uZoom', 'uBg']) this.uniforms[name] = gl.getUniformLocation(program, name);
            const buffer = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
            this.vao = gl.createVertexArray();
            gl.bindVertexArray(this.vao);
            gl.enableVertexAttribArray(0);
            gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
            this.textures = [0, 1].map(() => {
                const texture = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, texture);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                return texture;
            });
            this.eyeSize = [1, 1];
        }

        /** Copy an eye render (a canvas just drawn in the same task) into the compositor: index 0 = left, 1 = right. */
        upload(index, source) {
            const gl = this.gl;
            gl.bindTexture(gl.TEXTURE_2D, this.textures[index]);
            gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
            gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
            this.eyeSize = [source.width || 1, source.height || 1];
        }

        /** Draw the displayed picture. mode: anaglyph | sbs | sbs_cross. */
        draw(mode, settings, rig, background) {
            const gl = this.gl;
            const [w, h] = this.eyeSize;
            const width = mode === 'anaglyph' ? w : 2 * w;
            if (this.canvas.width !== width || this.canvas.height !== h) {
                this.canvas.width = width;
                this.canvas.height = h;
            }
            gl.viewport(0, 0, width, h);
            gl.useProgram(this.program);
            gl.bindVertexArray(this.vao);
            gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.textures[0]); gl.uniform1i(this.uniforms.uL, 0);
            gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.textures[1]); gl.uniform1i(this.uniforms.uR, 1);
            gl.uniform1i(this.uniforms.uMode, mode === 'anaglyph' ? 0 : mode === 'sbs_cross' ? 2 : 1);
            gl.uniform1i(this.uniforms.uMethod, Math.max(0, METHODS.findIndex(([key]) => key === settings.method)));
            gl.uniform1i(this.uniforms.uSwap, settings.swap ? 1 : 0);
            gl.uniform1f(this.uniforms.uShift, rig ? rig.shiftUv : 0);
            gl.uniform1f(this.uniforms.uZoom, rig ? rig.zoom : 1);
            gl.uniform3fv(this.uniforms.uBg, background || [0, 0, 0]);
            gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
    }

    function hexToRgb(hex) {
        const match = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || '');
        return match ? [1, 2, 3].map(i => parseInt(match[i], 16) / 255) : [0, 0, 0];
    }

    /** Fit a canvas of the given pixel size inside a box (CSS size), centred. */
    function fitCanvas(canvas, box) {
        const bw = box.clientWidth, bh = box.clientHeight;
        if (!canvas.width || !canvas.height || !bw || !bh) return;
        const scale = Math.min(bw / canvas.width, bh / canvas.height);
        canvas.style.width = `${Math.floor(canvas.width * scale)}px`;
        canvas.style.height = `${Math.floor(canvas.height * scale)}px`;
    }

    // ----- 3D settings controls, shared with the plugin -----
    const CONTROLS_HTML = `
<div class="s3d-row">
  <label class="s3d-group" title="How the two eyes are shown">Display
    <select data-s3d="display">${DISPLAYS.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select></label>
  <label class="s3d-group s3d-anaglyph-only" title="Anaglyph colour method (Dubois: best colours and least ghosting with red / cyan glasses)">Colours
    <select data-s3d="method">${METHODS.map(([k, l]) => `<option value="${k}">${l}</option>`).join('')}</select></label>
  <label class="s3d-group s3d-anaglyph-only" title="Tick when your glasses have the cyan filter on the LEFT eye (the usual glasses are red on the left)">
    <input type="checkbox" data-s3d="swap"> Cyan on the left</label>
</div>
<div class="s3d-row">
  <label class="s3d-group s3d-wide" title="Depth budget: the parallax between the nearest and the farthest part of the scene, in % of the picture width. 2-4 % is comfortable on a monitor; more is stronger but tires the eyes and shows more ghosting.">3D strength
    <input type="range" data-s3d="strength" min="0" max="8" step="0.1"><span class="s3d-value" data-s3d-value="strength"></span></label>
  <label class="s3d-group s3d-wide" title="Where the screen sits in the scene: 0 % = the nearest object is on the screen (everything goes behind it, the most comfortable); 100 % = the farthest is on the screen (everything comes out).">Screen plane
    <input type="range" data-s3d="screen" min="0" max="100" step="1"><span class="s3d-value" data-s3d-value="screen"></span></label>
</div>`;

    class SettingsPanel {
        constructor(container, onChange) {
            this.container = container;
            this.onChange = onChange;
            this.values = { ...DEFAULTS };
            container.innerHTML = CONTROLS_HTML;
            this.inputs = {};
            container.querySelectorAll('[data-s3d]').forEach(input => {
                this.inputs[input.dataset.s3d] = input;
                input.addEventListener(input.type === 'range' ? 'input' : 'change', () => this._read());
            });
            this._timer = null;
            this._render();
            fetch('api/settings', { cache: 'no-store' }).then(r => (r.ok ? r.json() : null)).then(data => {
                if (data) { this.values = { ...DEFAULTS, ...data }; this._render(); this.onChange(this.values, false); }
            }).catch(() => {});
        }

        set(key, value) { this.values[key] = value; this._render(); this.onChange(this.values, true); this._save(); }

        _read() {
            for (const [key, input] of Object.entries(this.inputs)) {
                this.values[key] = input.type === 'checkbox' ? input.checked : input.type === 'range' ? Number(input.value) : input.value;
            }
            this._render();
            this.onChange(this.values, true);
            this._save();
        }

        _render() {
            for (const [key, input] of Object.entries(this.inputs)) {
                if (input.type === 'checkbox') input.checked = !!this.values[key];
                else input.value = this.values[key];
            }
            const strength = this.container.querySelector('[data-s3d-value="strength"]');
            const screen = this.container.querySelector('[data-s3d-value="screen"]');
            if (strength) strength.textContent = `${Number(this.values.strength).toFixed(1)} %`;
            if (screen) screen.textContent = `${Math.round(this.values.screen)} %`;
            this.container.querySelectorAll('.s3d-anaglyph-only').forEach(el => { el.style.display = this.values.display === 'anaglyph' ? '' : 'none'; });
        }

        _save() {
            clearTimeout(this._timer);
            this._timer = setTimeout(() => this.flush(), 250);
        }

        /** Send the settings now (before an export that uses them). */
        flush() {
            clearTimeout(this._timer);
            return fetch('api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(this.values) }).catch(() => {});
        }

        /** Short name of the current Display mode, for messages. */
        displayLabel() {
            return ({ anaglyph: 'anaglyph', sbs: 'side by side', sbs_cross: 'cross-eyed side by side', mono: 'mono (2D)' })[this.values.display] || this.values.display;
        }
    }

    window.Stereo3D = { computeRig, Compositor, SettingsPanel, hexToRgb, fitCanvas, DEFAULTS, METHODS, DISPLAYS };
})();
