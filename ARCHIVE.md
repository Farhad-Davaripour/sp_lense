# Historical work

The 12 former archive branches are preserved as annotated Git tags. Each tag has the same name as its former branch and identifies the same final commit. These tags are separate from the [paper tags](README.md#using-this-repository).

| Archive tag | Final commit |
| --- | --- |
| [`archive/codex/arena-visual-review-20261108`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/arena-visual-review-20261108) | [`181945a86a79`](https://github.com/Farhad-Davaripour/sp_lense/commit/181945a86a7981ef7eaab42e23257a1bc7e9edb7) |
| [`archive/codex/last-layer-four-model-evaluation-20261109`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/last-layer-four-model-evaluation-20261109) | [`1bdf548e9a07`](https://github.com/Farhad-Davaripour/sp_lense/commit/1bdf548e9a0752a282f7ba4bc0ce227df7f691b5) |
| [`archive/codex/qwen38-colab-pilot`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/qwen38-colab-pilot) | [`221aa330e871`](https://github.com/Farhad-Davaripour/sp_lense/commit/221aa330e87142c9e5c182535dc65b751db050ab) |
| [`archive/codex/research3-gate-heldout24`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/research3-gate-heldout24) | [`6e3cb97490b5`](https://github.com/Farhad-Davaripour/sp_lense/commit/6e3cb97490b5cb19a80eb85cb347081c4cc68e0c) |
| [`archive/codex/research3-ridge-results-review`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/research3-ridge-results-review) | [`dbc00e3ab77d`](https://github.com/Farhad-Davaripour/sp_lense/commit/dbc00e3ab77d570ea61a23d436be09aa4b2ee56d) |
| [`archive/codex/research4-mac-shared-adapter-layers-20261109`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/research4-mac-shared-adapter-layers-20261109) | [`f6c67c1d2c90`](https://github.com/Farhad-Davaripour/sp_lense/commit/f6c67c1d2c9045c4767440b3286c3062674b7587) |
| [`archive/codex/research4-manuscript-review`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/research4-manuscript-review) | [`857150f77256`](https://github.com/Farhad-Davaripour/sp_lense/commit/857150f77256304f3943cf6e149a3163072e9fa0) |
| [`archive/codex/shared-nonlinear-comply`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/codex/shared-nonlinear-comply) | [`20f2b6f9f9c0`](https://github.com/Farhad-Davaripour/sp_lense/commit/20f2b6f9f9c08c5df814b5673aa7a30ec9b7172f) |
| [`archive/counterfactual-protected-steering-v4`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/counterfactual-protected-steering-v4) | [`7e8413dfc305`](https://github.com/Farhad-Davaripour/sp_lense/commit/7e8413dfc305f1f6d25e1ad5793f7e9f0811d77c) |
| [`archive/facfs-stage-g-v2-hook-compatibility`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/facfs-stage-g-v2-hook-compatibility) | [`9742153927a3`](https://github.com/Farhad-Davaripour/sp_lense/commit/9742153927a328b60c357383b5fa55ab8476d817) |
| [`archive/fixed-axis-fisher-shielding`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/fixed-axis-fisher-shielding) | [`33f3da68a45e`](https://github.com/Farhad-Davaripour/sp_lense/commit/33f3da68a45ecb051919847659e513b6d55a9d8e) |
| [`archive/gradient-specificity-v3`](https://github.com/Farhad-Davaripour/sp_lense/tree/archive/gradient-specificity-v3) | [`ae1159d9f7e8`](https://github.com/Farhad-Davaripour/sp_lense/commit/ae1159d9f7e8059eca2c00ab64c4740dafa04697) |

## Inspect an archived revision

Select a tag above to browse its files on GitHub. To inspect the final commit locally without changing the working tree, fetch the tags and use the full tag reference.

```sh
git fetch origin --tags
git show --no-patch refs/tags/archive/codex/research4-manuscript-review
```

To continue a line of work, create a new local branch from the tag. Leave the tag in place so the historical reference stays reproducible.
