# Stage 10 실험 보고서

Medium의 전체 검증 사용자 2,016명에서 소형 모델이 가장 높은 NDCG@10을 기록했다. 기본 모델은 학습 그룹의 순서를 잘 맞췄지만 Medium 검증에서는 ALS보다 낮았다. 두 모델 모두 같은 검증 ALS 후보를 받았고, 최종 지표에는 후보에 정답이 없는 사용자도 포함했다.

## 시간 분할과 학습

학습에는 기존 Stage 9의 13개 특징과 원본 레이블을 사용했다. 2020-08-12 이전 거래로 특징을 계산하고 08-12 이상 08-26 미만의 구매를 정답으로 삼았다. 검증 시점에는 08-26 이전의 train과 ranker_label로 ALS·인기도와 특징을 새로 계산했다. 검증 사용자는 08-26 이상 09-09 미만 validation의 사용자 ID로 정했다. 이 기간의 상품 ID는 정답과 데이터 일관성 확인에만 사용했다. test 파일은 읽지 않았다. Stage 3 상품 모집단에는 분할 전 전체 기간의 구매 빈도가 반영된 한계가 남는다.

LambdaRank는 한 사용자 안에서 positive가 negative보다 앞서도록 점수를 조정하고, 위치 교환이 NDCG에 미치는 영향으로 비교의 가중치를 정한다. 사용자별로 정렬한 뒤 연속 행 개수를 Int32 group 배열로 만들었다. 학습과 검증에서 각각 그룹 합계, 최대 100개, 사용자·상품 중복을 검사했다. 학습 입력에서만 단일 레이블 그룹을 제외했다. 원본 후보, 구매 정답, 검증 모집단은 그대로 사용했다.

| 데이터 | 원본 그룹 | 원본 행 | positive | all-zero | all-one | 유효 그룹 | 유효 비율 | 실제 학습 행 | 검증 사용자 | 검증 후보 적중 사용자 |
|---|---|---|---|---|---|---|---|---|---|---|
| Small | 4439 | 443900 | 36 | 4406 | 0 | 33 | 0.743% | 3300 | 439 | 45 |
| Medium | 18987 | 1898700 | 169 | 18833 | 0 | 154 | 0.811% | 15400 | 2016 | 197 |

## Stage 9 구매 누락 원인

고유 사용자·상품 쌍을 기준으로 후보에 없는 구매에 순서대로 한 사유만 부여했다. ① train에 사용자가 없음 ② train에 상품이 없음 ③ 사용자가 이미 구매 ④ 앞 조건을 통과했지만 ALS 상위 100개에서 누락. 추천 가능 분모는 Stage 9의 train 사용자·상품 정책과 seen 제외 정책을 모두 충족한 구매 쌍이다.

| 데이터 | 전체 구매 | 포함 | cold 사용자 | cold 상품 | 기구매 | 추천 가능 ALS 누락 | 추천 가능 분모 | 전체 포함률 | 추천 가능 포함률 |
|---|---|---|---|---|---|---|---|---|---|
| Small | 1071 | 36 | 47 | 193 | 47 | 748 | 784 | 3.361% | 4.592% |
| Medium | 6152 | 169 | 387 | 907 | 219 | 4470 | 4639 | 2.747% | 3.643% |

## 모델 크기와 과적합

공통 설정은 CPU LambdaRank, NDCG@10, 트리 최대 300개, 학습률 0.05, 열 샘플 비율 0.8, early stopping 30회, 스레드 4개다. seed 42를 모델·특징 샘플·데이터·bagging에 적용하고 deterministic과 열 단위 histogram을 사용했다. 기본은 leaves 31, 깊이 무제한, min_child_samples 30, L2 1.0이다. 소형은 leaves 7, 깊이 3, min_child_samples 50, L2 5.0이다.

| 데이터 | 모델 | best iteration | native train | native validation | native 차이 | 적중 그룹 train | 적중 그룹 validation | 적중 그룹 차이 |
|---|---|---|---|---|---|---|---|---|
| Small | baseline | 75 | 1.000000 | 0.914075 | 0.085925 | 1.000000 | 0.161758 | 0.838242 |
| Small | compact | 3 | 0.418679 | 0.913909 | -0.495230 | 0.418679 | 0.160132 | 0.258547 |
| Medium | baseline | 66 | 0.979545 | 0.914477 | 0.065068 | 0.979545 | 0.124805 | 0.854740 |
| Medium | compact | 3 | 0.211184 | 0.919099 | -0.707916 | 0.211184 | 0.172103 | 0.039081 |

차이는 train − validation이다. Native 지표는 학습에 혼합 그룹만 있고 검증에 무양성 그룹이 다수 있어 분모와 무양성 처리의 영향을 받는다. 오른쪽 세 열은 두 기간 모두 후보에 positive가 있는 그룹에서 후보 내 구매만 정답으로 삼고 실제 점수 동점 규칙을 적용했다. Medium 기본 모델의 큰 격차는 과적합 가능성을 보여준다. 본 성능 비교에서는 후보 밖 구매까지 정답으로 포함한다. Early stopping과 모델 비교에 동일 검증 기간을 사용했으므로 독립 기간의 일반화 성능은 확인하지 않았다.

## 검증 성능

| 데이터 | 설정 | 방법 | NDCG@10 전체 | NDCG@10 적중 사용자 | Recall@10 | Hit@10 | Coverage@10 | Diversity@10 | 후보 Recall@100 | ALS 대비 NDCG | ALS 대비 Recall |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Small | 공통 | ALS | 0.009051 | 0.088299 | 0.012533 | 0.029613 | 0.111449 | 0.860339 | 0.043758 | +0.00% | +0.00% |
| Small | baseline | LightGBM | 0.010054 | 0.098083 | 0.015502 | 0.031891 | 0.122097 | 0.873197 | 0.043758 | +11.08% | +23.69% |
| Small | baseline | LightGBM + 규칙 | 0.009345 | 0.091164 | 0.014262 | 0.029613 | 0.128283 | 0.916376 | 0.043758 | +3.25% | +13.80% |
| Small | compact | LightGBM | 0.009377 | 0.091480 | 0.015290 | 0.036446 | 0.076057 | 0.888838 | 0.043758 | +3.60% | +22.00% |
| Small | compact | LightGBM + 규칙 | 0.008540 | 0.083316 | 0.013392 | 0.031891 | 0.077274 | 0.919160 | 0.043758 | -5.64% | +6.85% |
| Medium | 공통 | ALS | 0.007292 | 0.074622 | 0.009383 | 0.028770 | 0.053146 | 0.807826 | 0.037241 | +0.00% | +0.00% |
| Medium | baseline | LightGBM | 0.006523 | 0.066755 | 0.010355 | 0.027282 | 0.049345 | 0.848942 | 0.037241 | -10.54% | +10.36% |
| Medium | baseline | LightGBM + 규칙 | 0.006042 | 0.061828 | 0.008668 | 0.026290 | 0.049752 | 0.896360 | 0.037241 | -17.15% | -7.62% |
| Medium | compact | LightGBM | 0.008498 | 0.086960 | 0.011452 | 0.032738 | 0.030442 | 0.856184 | 0.037241 | +16.53% | +22.05% |
| Medium | compact | LightGBM + 규칙 | 0.008149 | 0.083394 | 0.010292 | 0.030754 | 0.031155 | 0.893659 | 0.037241 | +11.76% | +9.68% |

NDCG의 두 열은 모두 사용자의 전체 실제 구매를 분모로 사용한다. 적중 사용자 열만 후보 안에 정답이 있는 사용자로 조건을 건다. 후보 Recall@100은 사용자별 recall의 평균이며 앞의 고유 구매 쌍 포함률과 분모가 다르다. Coverage는 추천된 고유 상품 수를 검증 이력의 카탈로그 크기로 나눈 값이다. Diversity는 반환 목록에서 서로 다른 카테고리 쌍의 비율이다. 2개 미만이면 0이며 해당 사용자는 두 데이터셋 모두 0명이었다.

점수 동점은 ALS 순위, article_id 순으로 결정했다. 상위부터 기구매·중복 상품을 제외하고 product_code당 1개, 카테고리당 4개까지 선택했다. 결측 코드는 각각 하나의 미상 그룹으로 세며 제한과 다양성 계산에 동일하게 적용했다. 중복·기구매·제품·카테고리 위반률은 모두 0이었다. Small은 전원 10개를 받았다. Medium은 두 설정 모두 한 사용자에게 8개를 반환해 10개 충족률은 99.9504%였다. 사용자당 평균 추천 수, 10개 충족률, 규칙 전 위반률도 각 overall.csv와 segments.csv에 저장했다.

Medium 소형 모델에 규칙을 적용하면 다양성은 늘지만 일부 적중 상품이 밀려 NDCG와 Recall이 내려간다. ALS 대비 정확도 개선은 유지하지만 카탈로그 도달 범위는 작아졌다. Cold 사용자의 후보는 전부 인기도 fallback이며 ALS 점수는 null이었다. Small 39명·3,900행, Medium 164명·16,400행.

## 구매 이력별 NDCG@10

| 데이터 | 설정 | 구매 수 | 사용자 | ALS | LightGBM | LightGBM + 규칙 |
|---|---|---|---|---|---|---|
| Small | baseline | cold | 39 | 0.013608 | 0.014619 | 0.010245 |
| Small | baseline | 1-5 | 38 | 0.007636 | 0.000000 | 0.000000 |
| Small | baseline | 6-20 | 121 | 0.011462 | 0.013549 | 0.013549 |
| Small | baseline | 21+ | 241 | 0.007327 | 0.009146 | 0.008562 |
| Small | compact | cold | 39 | 0.013608 | 0.022615 | 0.018819 |
| Small | compact | 1-5 | 38 | 0.007636 | 0.010129 | 0.010599 |
| Small | compact | 6-20 | 121 | 0.011462 | 0.007043 | 0.005445 |
| Small | compact | 21+ | 241 | 0.007327 | 0.008288 | 0.008107 |
| Medium | baseline | cold | 164 | 0.009804 | 0.001464 | 0.001464 |
| Medium | baseline | 1-5 | 162 | 0.007520 | 0.007721 | 0.007399 |
| Medium | baseline | 6-20 | 432 | 0.004514 | 0.005348 | 0.004412 |
| Medium | baseline | 21+ | 1258 | 0.007889 | 0.007432 | 0.007023 |
| Medium | compact | cold | 164 | 0.009804 | 0.013609 | 0.012017 |
| Medium | compact | 1-5 | 162 | 0.007520 | 0.013524 | 0.013420 |
| Medium | compact | 6-20 | 432 | 0.004514 | 0.005346 | 0.005642 |
| Medium | compact | 21+ | 1258 | 0.007889 | 0.008266 | 0.007827 |

## 특징 중요도 상위 10개

| 순위 | Small baseline | Small compact | Medium baseline | Medium compact |
|---|---|---|---|---|
| 1 | als_rank (19.8%) | item_recent_28d_popularity (52.4%) | als_score (13.7%) | item_recent_28d_popularity (39.3%) |
| 2 | price_difference (15.9%) | als_rank (23.3%) | als_rank (13.6%) | als_rank (36.3%) |
| 3 | item_recent_28d_popularity (15.6%) | price_difference (13.0%) | item_recent_28d_popularity (13.3%) | item_average_price (9.4%) |
| 4 | als_score (15.0%) | user_purchase_count (4.8%) | price_difference (13.2%) | als_score (7.4%) |
| 5 | item_average_price (11.3%) | user_average_price (3.8%) | item_average_price (12.8%) | days_since_last_purchase (3.5%) |
| 6 | user_average_price (6.9%) | category_match (2.2%) | days_since_last_purchase (8.0%) | item_recent_7d_popularity (3.3%) |
| 7 | days_since_last_purchase (4.9%) | als_score (0.4%) | user_average_price (8.0%) | price_difference (0.8%) |
| 8 | user_purchase_count (3.8%) | user_recent_7d_count (0.0%) | user_unique_item_count (5.6%) | user_purchase_count (0.0%) |
| 9 | user_recent_28d_count (2.8%) | user_recent_28d_count (0.0%) | user_purchase_count (4.8%) | user_recent_7d_count (0.0%) |
| 10 | item_recent_7d_popularity (1.9%) | user_unique_item_count (0.0%) | item_recent_7d_popularity (2.8%) | user_recent_28d_count (0.0%) |

괄호는 전체 gain에 대한 비중이다. Medium 기본 모델은 ALS 점수·순위·가격 차이·최근 28일 인기도를 모두 활용했다. 소형 모델은 최근 28일 인기도와 ALS 순위에 대부분의 gain이 집중됐다. 최근 7일 인기도와 마지막 구매 경과 일수의 기여는 더 작았고, 소형 Medium에서는 category_match를 분기에 사용하지 않았다. gain과 split은 이 학습 표본에서 선택된 분할의 통계이며 인과 효과를 측정하지 않는다.

## 실행 비용

| 데이터 | 설정 | 실행 최대 RSS MB | swap 최대 증가 B | 전체 실행 초 | 학습 초 | 배치 예측·정렬 초 | greedy 초 | 개별 평균 ms | 개별 P95 ms | 배치 행/초 | 모델 B |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Small | baseline | 366.1 | 0 | 1.799 | 0.2146 | 0.0273 | 0.0020 | 0.2847 | 0.3344 | 1,609,370 | 241584 |
| Small | compact | 366.1 | 0 | 1.799 | 0.0265 | 0.0056 | 0.0020 | 0.2402 | 0.2783 | 7,878,737 | 5890 |
| Medium | baseline | 517.4 | 0 | 7.020 | 0.4081 | 0.1234 | 0.0091 | 0.2969 | 0.3489 | 1,634,311 | 231675 |
| Medium | compact | 517.4 | 0 | 7.020 | 0.0681 | 0.0221 | 0.0095 | 0.2334 | 0.2793 | 9,121,759 | 6149 |

최대 RSS와 전체 시간은 두 모델 및 검증 ALS 준비를 포함한 데이터셋별 단일 실행 측정치다. 개별 지연은 사용자 한 명의 특징 행렬 변환·예측·정렬·greedy를 별도 실행해 측정했다. 배치 처리량은 배치 예측·정렬 구간 기준이다. 두 실행 모두 macOS 시스템 swap은 시작과 종료 시 6,606,553,088 B였으며 관측된 증가는 없었다. 10 GB 목표와 12 GB 한도 안에서 원래 규모를 유지했다.

## 실제 Medium 사용자 예시

| user_idx | 방법 | 상위 10개 article_id 순서 |
|---|---|---|
| 35 | ALS | 610776002, 610776001, 778064003, 800691007, 554772002, 108775015, 278811006, 516000001, 507910001, 610776033 |
| 35 | LightGBM | 610776002, 610776001, 278811006, 717490064, 800691008, 717490008, 717490010, 748355002, 572797001, 688105002 |
| 35 | LightGBM + 규칙 | 610776002, 278811006, 717490064, 800691008, 748355002, 572797001, 688105002, 373506004, 636323001, 736870001 |

## 파일과 재현

구현은 configs/base.yaml, cli.py, monitoring/ranking.py와 새 models/ranker.py, pipelines/ranker_data.py, pipelines/ranker.py, pipelines/ranker_evaluation.py, tests/unit/test_ranker.py에 있다. 각각 설정·명령·중단 한도, 학습/점수/greedy, 시점별 데이터·누락 분류, 저장/로드와 실험, 평가, 합성 회귀 테스트를 담당한다.

- Small 결과 디렉터리 `artifacts/small/ranker/960842f724424d0e90d28cda5c2f06f1`

- Medium 결과 디렉터리 `artifacts/medium/ranker/e45b95da8c5e4eb2bf525ea8ac4cfb01`

각 실행의 baseline/ 및 compact/에 model.txt, model_metadata.json, feature_schema.json, training_history.json, feature_importance.csv, overall.csv, segments.csv, per_user.parquet, validation_predictions.parquet, reranked_recommendations.parquet이 있다. 공통 입력과 validation_als/, data_metadata.json, resource_usage.json은 한 단계 위에 있다. 리소스 보고서는 reports/resource_usage/에도 있다. 모델·대용량 데이터는 기존 Git 제외 규칙에 포함된다.

```bash
uv run hm-recsys train-ranker --config configs/data_small.yaml
uv run hm-recsys train-ranker --config configs/data_medium.yaml
uv run hm-recsys evaluate-ranker --config configs/data_medium.yaml --model-dir artifacts/medium/ranker/e45b95da8c5e4eb2bf525ea8ac4cfb01/compact
uv run hm-recsys rerank --config configs/data_small.yaml --model-dir artifacts/small/ranker/960842f724424d0e90d28cda5c2f06f1/baseline
uv run pytest -m "not integration" -v
uv run ruff check .
uv run mypy src
```

기존 테스트 20개와 신규 테스트 4개가 통과했고 integration 1개는 지정한 필터로 제외했다. Ruff 통과, mypy 소스 29개 통과. 기존 Starlette 경고와 LightGBM 4.7의 eval_set 폐기 예정 경고가 있다. 저장 모델의 예측·순위를 검사했고, 별도 CLI 재실행에서도 Small 기본·Medium 소형 모델의 예측, 최종 추천 및 사용자별 Parquet 값이 일치했다. 요청된 구현과 오프라인 측정을 완료했다. 다음 검증에서는 다른 시간 구간에서 작은 모델의 개선이 반복되는지, 추천 가능 구매가 후보에 진입하는 비율이 달라지는지 확인하는 편이 유용하다.
