# NEUROVEIL — Third-Party Software Notices & Acknowledgements

NEUROVEIL incorporates and depends on open-source software packages whose copyright and license rights remain exclusively with their respective authors and contributors. Nothing in NEUROVEIL's project license restricts or supersedes the rights granted by these upstream licenses.

---

## 1. Frontend Production Dependencies (Bundled in `frontend/dist/`)

| Package | Verified Version | SPDX License | Upstream Copyright Notice |
| :--- | :--- | :--- | :--- |
| `react` | `18.3.1` | `MIT` | Copyright (c) Facebook, Inc. and its affiliates. |
| `react-dom` | `18.3.1` | `MIT` | Copyright (c) Facebook, Inc. and its affiliates. |
| `plotly.js-dist-min` | `2.35.3` | `MIT` | Copyright (c) 2021 Plotly, Inc. |
| `lucide-react` | `0.468.0` | `ISC` | Copyright (c) for portions of Lucide are held by Cole Bemis 2013–2022 as part of Feather (MIT). All other copyright (c) for Lucide are held by Lucide Contributors 2022. |
| `scheduler` | `0.23.2` | `MIT` | Copyright (c) Facebook, Inc. and its affiliates. |
| `js-tokens` | `4.0.0` | `MIT` | Copyright (c) 2014, 2015, 2016, 2017, 2018 Simon Lydell. |
| `loose-envify` | `1.4.0` | `MIT` | Copyright (c) 2015 Andres Suarez. |

---

## 2. Python Direct Runtime Dependencies (`pyproject.toml`)

| Package | Verified Version (`.venv`) | License | Upstream Copyright / Attribution (`.dist-info`) |
| :--- | :--- | :--- | :--- |
| `numpy` | `2.5.5` | `BSD-3-Clause` (+ `0BSD`, `MIT`, `Zlib`, `CC0-1.0`) | Copyright (c) 2005–2025, NumPy Developers. |
| `pandas` | `3.1.2` | `BSD-3-Clause` | Copyright (c) 2008–2011, AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team. |
| `scipy` | `1.18.1` | `BSD-3-Clause` | Copyright (c) 2001–2002 Enthought, Inc. 2003, SciPy Developers. |
| `scikit-learn` | `1.10.0` | `BSD-3-Clause` | Copyright (c) 2007–2026 The scikit-learn developers. |
| `pydantic` | `2.14.4` | `MIT` | Copyright (c) 2017 to present Pydantic Services Inc. and individual contributors. |
| `fastapi` | `0.168.1` | `MIT` | Copyright (c) 2018 Sebastián Ramírez. |
| `python-multipart` | `0.0.34` | `Apache-2.0` | python-multipart contributors (no upstream `NOTICE` file present in wheel). |
| `uvicorn` | `0.57.0` | `BSD-3-Clause` | Copyright (c) 2017–present, Encode OSS Ltd. |
| `Jinja2` | `3.1.6` | `BSD-3-Clause` | Copyright 2007 Pallets. |
| `joblib` | `1.6.0` | `BSD-3-Clause` | Copyright (c) 2008–2021, The joblib developers. |
| `skops` | `0.16.0` | `MIT` | Copyright (c) 2021 Hugging Face Inc. |
| `shap` | `0.54.1` | `MIT` | Copyright (c) 2018 Scott Lundberg. |
| `lime` | `0.2.0.1` | `BSD-2-Clause` | Copyright (c) 2016, Marco Tulio Correia Ribeiro. |
| `fairlearn` | `0.15.0` | `MIT` | Copyright (c) Microsoft Corporation and Fairlearn contributors. |

---

## 3. Notable Transitive Python Dependencies (Weak File-Level Copyleft)

| Package | Verified Version (`.venv`) | SPDX License | Attribution & Obligation Note |
| :--- | :--- | :--- | :--- |
| `certifi` | `2026.11.20` | `MPL-2.0` | Contains Mozilla CA root certificate bundle (`certdata.txt`) under MPL-2.0 (Author: Kenneth Reitz & contributors). Used unmodified as a transitive dependency (installed from PyPI, not vendored). Source: https://github.com/certifi/python-certifi · License: https://mozilla.org/MPL/2.0/ |
| `tqdm` | `4.70.1` | `MPL-2.0 AND MIT` | MPL-2.0 2015–2026 (c) Casper da Costa-Luis; MIT 2016 (c) on behalf of Google Inc.; MIT 2013 (c) Noam Yorav-Raphael (original author). Used unmodified as a transitive dependency (installed from PyPI, not vendored). Source: https://github.com/tqdm/tqdm · Licenses: https://mozilla.org/MPL/2.0/ and https://spdx.org/licenses/MIT.html |

---

## 4. Benchmark Datasets

Built-in benchmark datasets (`Breast Cancer Wisconsin` via scikit-learn; `Adult Income` and `Taiwan Credit Default` fetched on demand via OpenML) are third-party public research datasets owned and licensed by their respective original providers and repositories. NEUROVEIL does not claim ownership of any third-party dataset.

---

## 5. Required Permission Notices (MIT, ISC, BSD, Apache-2.0, MPL-2.0)

### MIT License Notice
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

### ISC License Notice (`lucide-react`)
> Permission to use, copy, modify, and/or distribute this software for any purpose with or without fee is hereby granted, provided that the above copyright notice and this permission notice appear in all copies.
>
> THE SOFTWARE IS PROVIDED "AS IS" AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS SOFTWARE INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS. IN NO EVENT SHALL THE AUTHOR BE LIABLE FOR ANY SPECIAL, DIRECT, INDIRECT, OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

### BSD 3-Clause / 2-Clause Notice (`numpy`, `pandas`, `scipy`, `scikit-learn`, `uvicorn`, `Jinja2`, `joblib`, `lime`)
> Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
> 1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
> 2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
> 3. Neither the name of the copyright holder nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission (where BSD-3-Clause applies).
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

### Apache License 2.0 & Mozilla Public License 2.0 Notices
- **Apache License 2.0 (`python-multipart==0.0.34`):** Licensed under the Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0). Distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. Verified no upstream `NOTICE` file is present in the installed wheel (`python-multipart-0.0.34.dist-info`). NEUROVEIL does not vendor or redistribute `python-multipart` in this repository (installed by users from PyPI with its full `LICENSE.txt`); if a future standalone bundle redistributes `python-multipart`, a full copy of the Apache-2.0 license text must accompany that distribution per Section 4(a).
- **Mozilla Public License 2.0 (`certifi==2026.11.20`, `tqdm==4.70.1`):** Subject to the terms of the Mozilla Public License, v. 2.0 (https://mozilla.org/MPL/2.0/). Neither package is modified or vendored in this repository; unmodified upstream source code is available at https://github.com/certifi/python-certifi and https://github.com/tqdm/tqdm.
