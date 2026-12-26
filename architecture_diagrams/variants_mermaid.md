# Variant diagrams (Mermaid source) — width-matched

New letter mapping (relabel-by-position):
- **Variant A** = baseline (old A)
- **Variant B** = FPRT ungated, the published mechanism (old E)
- **Variant C** = RR-surgical, proposed (old C)
- **Variant D** = surgical + FPRT (old D)
- **Variant E** = pre-surgical + FPRT (old B)

All variants share: Llama-3.2-3B-Instruct, plain "simple" prompt, beam=8,
max_len=800. The draft/window detail is in the §3.5 algorithm text, so the
figures stay high-level: each chain is kept to ~3 main boxes so all five
render at roughly the same width. Render each to PNG/PDF and save as
`variant_a` … `variant_e` in `template/images/`.

Shared styling (already pasted in each block):

```
classDef input  fill:#ffffff,stroke:#333,stroke-width:1.5px;
classDef model  fill:#f7e9c9,stroke:#b8860b,stroke-width:2px;
classDef gaze   fill:#e8eef7,stroke:#3b6ea5,stroke-width:1.5px;
classDef output fill:#eeeeee,stroke:#555,stroke-width:1.5px;
```

---

## Variant A — baseline

```mermaid
flowchart LR
  in["Newsela article"]:::input
  m["Llama-3.2-3B<br/><i>simple prompt</i>"]:::model
  out[/"Variant A output"/]:::output
  in --> m --> out

  classDef input  fill:#ffffff,stroke:#333,stroke-width:1.5px;
  classDef model  fill:#f7e9c9,stroke:#b8860b,stroke-width:2px;
  classDef output fill:#eeeeee,stroke:#555,stroke-width:1.5px;
```

---

## Variant B — FPRT ungated (published mechanism)

```mermaid
flowchart LR
  in["Newsela article"]:::input
  m["Llama-3.2-3B<br/>FPRT-guided decoding<br/>w_FPRT = -2"]:::model
  out[/"Variant B output"/]:::output
  in --> m --> out

  classDef input  fill:#ffffff,stroke:#333,stroke-width:1.5px;
  classDef model  fill:#f7e9c9,stroke:#b8860b,stroke-width:2px;
  classDef output fill:#eeeeee,stroke:#555,stroke-width:1.5px;
```

---

## Variant C — RR-surgical (proposed)

```mermaid
flowchart LR
  in["Newsela article"]:::input
  m["Llama-3.2-3B<br/><i>simple prompt</i>"]:::model
  surg["RR-surgical:<br/>score sentences,<br/>rewrite top-k windows"]:::gaze
  out[/"Variant C output"/]:::output
  in --> m --> surg --> out

  classDef input  fill:#ffffff,stroke:#333,stroke-width:1.5px;
  classDef model  fill:#f7e9c9,stroke:#b8860b,stroke-width:2px;
  classDef gaze   fill:#e8eef7,stroke:#3b6ea5,stroke-width:1.5px;
  classDef output fill:#eeeeee,stroke:#555,stroke-width:1.5px;
```

---

## Variant D — surgical + FPRT

```mermaid
flowchart LR
  in["Newsela article"]:::input
  m["Llama-3.2-3B<br/>FPRT-gated decoding"]:::model
  surg["RR-surgical:<br/>score sentences,<br/>rewrite top-k windows"]:::gaze
  out[/"Variant D output"/]:::output
  in --> m --> surg --> out

  classDef input  fill:#ffffff,stroke:#333,stroke-width:1.5px;
  classDef model  fill:#f7e9c9,stroke:#b8860b,stroke-width:2px;
  classDef gaze   fill:#e8eef7,stroke:#3b6ea5,stroke-width:1.5px;
  classDef output fill:#eeeeee,stroke:#555,stroke-width:1.5px;
```

---

## Variant E — pre-surgical + FPRT

```mermaid
flowchart LR
  in["Newsela article"]:::input
  surg["RR-surgical<br/>on the source"]:::gaze
  m["Llama-3.2-3B<br/>FPRT-gated decoding"]:::model
  out[/"Variant E output"/]:::output
  in --> surg --> m --> out

  classDef input  fill:#ffffff,stroke:#333,stroke-width:1.5px;
  classDef model  fill:#f7e9c9,stroke:#b8860b,stroke-width:2px;
  classDef gaze   fill:#e8eef7,stroke:#3b6ea5,stroke-width:1.5px;
  classDef output fill:#eeeeee,stroke:#555,stroke-width:1.5px;
```
