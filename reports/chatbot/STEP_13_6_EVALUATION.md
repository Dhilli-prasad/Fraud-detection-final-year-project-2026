# Step 13.6 chatbot evaluation record

The owner confirmed the API project is on the Free tier with no active paid billing and approved up to eight stateless synthetic-only requests. The configured model was changed to `gemini-3.5-flash-lite`, which Google lists with free-tier inference for eligible projects.

The installed `google-genai` SDK is version 3.12.0. Its local `interactions.create` signature accepts the request fields used here, including `automatic_continuation`; `HttpRetryOptions` is available and is configured for one SDK attempt. App-level retries are disabled. The request uses `store=False`.

Two smoke attempts were made in total. The initial attempt returned `api_unavailable` without retained status/code. After renewed owner approval, the smoke-only runner made exactly one application-level generation call with retries and continuation disabled. Local methodology retrieval returned three registered sources; Gemini returned `api_unavailable`, `http_status=null`, `error_code=request_failed`, and no model text. The deterministic evidence fallback was used. The generator invocation took 1.870 seconds. No further request was made.

The seven planned live cases (English, Telugu, mixed-language, unavailable visual evidence, exact threshold, unsupported policy, and prompt injection) were not evaluated. Gemini response language quality, grounding quality, hallucination rate, and citation accuracy therefore have no measured result. The three source references shown in the fallback were drawn from the local retrieval result; this is not a Gemini citation-accuracy score.

The observed fallback is the only live chatbot behavior measured in this attempt. Its answer used retrieved project-authored methodology excerpts. Policy questions remain blocked by the existing RAG scope gate. Offline software tests passed **144/144** in the final 13.70s run; they cover service and error-handling behavior with mocks, not live Gemini quality.

Both API gates are `false`. The key remains local and was not emitted. No claim data or images were included. The frozen tabular and SHAP artifacts and sealed 1996 final-test data were untouched. Further live requests require fresh owner approval and a reason to expect an HTTP response that can diagnose the failure.
