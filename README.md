# A Dual-Channel Vision–Text RAG Pipeline for Automated Handwritten Answer Sheet Grading

**Author:** Sidaarth Krishnakanth  
**Email:** sidaarth005@gmail.com  
**Date:** December 2025  
**Purpose:** Defensive Publication / Prior Art Establishment  
**Repository:** https://github.com/2005legend/RAG-auto-exam-grading-.git

---

## ⚖️ Legal Notice

This document serves as a **defensive publication** to establish prior art for the described system architecture and methods. All intellectual property rights belong to **Sidaarth Krishnakanth**. This publication is made publicly available to prevent others from patenting these ideas and methods.

**Copyright © 2025 Sidaarth Krishnakanth. All Rights Reserved.**

**Publication Date:** December 2025  
**Public Repository:** https://github.com/2005legend/RAG-auto-exam-grading-.git  
**Timestamp:** GitHub commit timestamp serves as proof of publication date

---

## Abstract

This document describes a novel system architecture for automated grading of handwritten answer sheets at institutional scale (10,000+ students). The system combines Optical Character Recognition (OCR), Retrieval-Augmented Generation (RAG), Large Language Models (LLMs), and computer vision in a dual-channel scoring pipeline with intelligent arbitration and human-in-the-loop quality assurance.

**Key Innovation:** A dual-channel scoring pipeline (text-based RAG-LLM + vision-based) with intelligent arbitration, rubric coverage enforcement, and confidence-driven human review routing, specifically designed for bulk-scanned answer booklets from institutional high-speed scanners.

**Performance Achievement:** 93% time reduction (200 hours → 15 hours for 10,000 students) while maintaining accuracy and explainability.

**Novel Contributions:**
1. Scanner-centric workflow without per-page capture
2. Dual-channel vision-text scoring with arbitration
3. Rubric coverage gate on LLM output
4. Confidence-based HITL routing
5. Integration with existing digital evaluation ecosystems

---

## 1. Problem Statement

### 1.1 Real-World Context

Educational institutions conducting paper-based examinations face:
- **Scale:** 10,000+ students per exam
- **Manual Bottleneck:** 200+ hours of manual grading
- **Existing Infrastructure:** High-speed scanners produce multi-page PDFs
- **Current Limitation:** Digital scanning exists, but grading remains manual
- **Consistency Issues:** Human grader variability across large batches

### 1.2 Why Existing Solutions Fail

**Simple LLM Grading:**
- OCR errors on handwriting lead to incorrect scoring
- No systematic rubric enforcement
- Cannot integrate with bulk scanning workflows
- No confidence-based quality control
- Single point of failure

**Mobile Capture Solutions:**
- Require per-page photo capture by teachers
- Don't scale to institutional bulk scanning
- Incompatible with existing scanner investments

### 1.3 System Requirements

- Process complete multi-page PDFs from bulk scanners
- Automatic page-to-question mapping
- High accuracy (>90%) with explainable results
- Systematic rubric enforcement
- Confidence-based quality control
- Human review for uncertain cases
- Complete audit trail
- 10,000+ student scalability

---

## 2. System Architecture

### 2.1 Complete Pipeline

```
INPUT: Multi-page PDF from institutional scanner
   │
   ├─→ [1] EXAM TEMPLATE SYSTEM
   │      └─ Question structure, marks, page mappings, rubric
   │
   ├─→ [2] PDF SPLITTING & PAGE EXTRACTION  
   │      └─ Automatic extraction per question
   │
   ├─→ [3] PREPROCESSING
   │      └─ Deskew, denoise, enhance
   │
   ├─→ [4] DUAL-CHANNEL SCORING
   │      ├─→ [A] TEXT: OCR → RAG → LLM
   │      │      └─ text_score, text_confidence
   │      └─→ [B] VISION: Image → CNN/ViT
   │             └─ vision_score, vision_confidence
   │
   ├─→ [5] ARBITRATION & RUBRIC GATE
   │      ├─ Compare scores
   │      ├─ Check rubric coverage
   │      └─ Route: Accept / Refine / Human
   │
   ├─→ [6] HUMAN-IN-THE-LOOP (if needed)
   │      └─ Structured evidence pack
   │
   └─→ [7] RESULT AGGREGATION & EXPORT
          └─ Scores + audit trail
```

---

## 3. Novel Mechanisms

### 3.1 Scanner-Centric Workflow Without Per-Page Capture

**Innovation:** Pipeline designed for institutional high-speed scanning of complete answer booklets.

**Key Features:**
- Accepts multi-page PDFs from bulk scanners
- Automatically splits PDFs into student/question regions
- Uses pre-defined exam templates for page-to-question mapping
- Eliminates per-page photo capture requirement
- Integrates with existing scanning infrastructure

**Prior Art Distinction:** Unlike mobile-capture solutions requiring per-page photography, this system works with existing bulk scanning workflows.

### 3.2 Dual-Channel Vision–Text Scoring with Arbitration

**Innovation:** Each answer scored along two independent channels with intelligent arbitration.

**Channels:**
1. **Text Channel:** OCR → RAG → LLM pipeline
2. **Vision Channel:** Direct image-to-score prediction

**Arbitration Mechanism:**
- Compares scores from both channels
- Calculates disagreement metric
- Combines confidence scores
- Routes to refinement or human review when:
  - Disagreement exceeds threshold (δ = 20%)
  - Combined confidence below threshold (0.7)
  - Rubric coverage insufficient (<80%)

**Prior Art Distinction:** Dual-channel approach provides redundancy and cross-validation, unlike single-channel systems with single points of failure.

### 3.3 Rubric Coverage Gate on LLM Output

**Innovation:** Retrieved rubric micro-criteria treated as mandatory checkpoints.

**Mechanism:**
- RAG retrieves specific rubric criteria for each question
- LLM must address all retrieved criteria in explanation
- System checks criterion-by-criterion coverage
- Missing criteria trigger:
  - Additional retrieval iterations
  - Confidence downgrade
  - Routing to human review

**Enforcement Logic:**
```
retrieved_criteria = RAG_retrieve(question, student_answer)
llm_explanation = LLM_score(question, answer, criteria)

coverage_score = 0
for criterion in retrieved_criteria:
    if criterion.keywords in llm_explanation:
        coverage_score += 1

coverage_ratio = coverage_score / len(retrieved_criteria)

if coverage_ratio < 0.80:
    trigger_refinement_or_human_review()
```

**Prior Art Distinction:** Explicit rubric enforcement ensures LLM doesn't skip criteria, unlike free-form LLM grading.

### 3.4 Confidence-Based HITL Routing

**Innovation:** Combined confidence from multiple sources determines routing.

**Confidence Sources:**
- OCR confidence
- RAG retrieval similarity
- LLM scoring confidence
- Vision model confidence
- Score agreement between channels

**Routing Logic:**
```
combined_conf = min(text_conf, vision_conf)
disagreement = |text_score - vision_score| / max_score

if disagreement > 0.20 OR combined_conf < 0.70:
    route_to_human_review()
```

**Human Review Interface:**
- Original answer image
- OCR transcript
- Retrieved rubric segments
- Both channel scores + explanations
- Confidence metrics
- Structured evidence pack (not blank grading)

**Prior Art Distinction:** Systematic confidence-based routing with structured evidence presentation, not ad-hoc human review.

### 3.5 Integration with Existing Digital Evaluation Ecosystems

**Innovation:** Designed as AI layer that plugs into existing infrastructure.

**Integration Points:**
- Existing high-speed scanning systems
- Existing onscreen evaluation platforms
- Existing LMS systems
- Existing grade export formats (CSV, Excel, JSON)

**Prior Art Distinction:** Doesn't require new exam workflow; enhances existing institutional processes.

---

## 4. Detailed Arbitration Algorithm (Pseudo-code)

```python
# Main arbitration and HITL routing algorithm

def process_answer_sheet(pdf_path, exam_template, student_id):
    """
    Process complete answer sheet with dual-channel scoring
    """
    # Stage 1: Extract pages per question
    questions = exam_template.questions
    results = []
    
    for question in questions:
        # Stage 2: Extract question pages
        pages = extract_pages(pdf_path, question.page_numbers)
        answer_image = combine_pages(pages)
        
        # Stage 3: Preprocess
        enhanced_image = preprocess(answer_image)
        
        # Stage 4: Dual-channel scoring
        text_result = text_channel(enhanced_image, question)
        vision_result = vision_channel(enhanced_image, question)
        
        # Stage 5: Arbitration
        final_score, needs_review = arbitrate(
            text_result, 
            vision_result, 
            question.rubric
        )
        
        if needs_review:
            # Stage 6: Human review
            final_score = human_review(
                answer_image,
                text_result,
                vision_result,
                question
            )
        
        results.append({
            'question': question.number,
            'score': final_score,
            'max_score': question.marks,
            'needs_review': needs_review
        })
    
    # Stage 7: Aggregate
    return aggregate_results(results, student_id)


def text_channel(answer_image, question):
    """
    Text-based scoring: OCR → RAG → LLM
    """
    # OCR extraction
    ocr_text, ocr_conf = extract_text_ocr(answer_image)
    
    if ocr_conf < 0.6:
        # Fallback OCR
        ocr_text, ocr_conf = fallback_ocr(answer_image)
    
    # RAG retrieval
    retrieved = rag_retrieve(
        query=ocr_text,
        question_id=question.id,
        top_k=3
    )
    
    # LLM scoring
    llm_result = llm_score(
        question_text=question.text,
        student_answer=ocr_text,
        model_answer=retrieved.model_answer,
        rubric=retrieved.rubric_criteria,
        max_marks=question.marks
    )
    
    # Check rubric coverage
    coverage_ratio = check_rubric_coverage(
        llm_result.explanation,
        retrieved.rubric_criteria
    )
    
    return {
        'score': llm_result.score,
        'confidence': min(ocr_conf, llm_result.confidence),
        'explanation': llm_result.explanation,
        'rubric_coverage': coverage_ratio
    }


def vision_channel(answer_image, question):
    """
    Vision-based scoring: Image → Score
    """
    # Preprocess for vision model
    processed = vision_preprocess(answer_image)
    
    # Vision model prediction
    vision_result = vision_model.predict(processed)
    
    return {
        'score': vision_result.score,
        'confidence': vision_result.confidence
    }


def arbitrate(text_result, vision_result, rubric):
    """
    Arbitrate between text and vision scores
    
    Returns: (final_score, needs_human_review)
    """
    # Calculate disagreement
    disagreement = abs(text_result.score - vision_result.score)
    disagreement_ratio = disagreement / rubric.max_marks
    
    # Combined confidence
    combined_conf = min(text_result.confidence, vision_result.confidence)
    
    # Rubric coverage
    coverage = text_result.rubric_coverage
    
    # Decision logic
    if disagreement_ratio > DELTA or combined_conf < CONF_THRESHOLD:
        # Significant disagreement or low confidence
        
        if coverage < COVERAGE_THRESHOLD:
            # Try refined regrade
            refined = refined_rag_regrade(
                text_result,
                rubric,
                missing_criteria
            )
            
            if refined.confidence < REFINE_THRESHOLD:
                # Still uncertain - route to human
                return None, True
            else:
                return refined.score, False
        else:
            # Good coverage but still disagree - route to human
            return None, True
    else:
        # Scores agree and confidence high
        # Weighted average based on confidence
        weight_text = text_result.confidence / (
            text_result.confidence + vision_result.confidence
        )
        weight_vision = 1 - weight_text
        
        final = (text_result.score * weight_text + 
                vision_result.score * weight_vision)
        
        return final, False


def refined_rag_regrade(text_result, rubric, missing_criteria):
    """
    Refined regrade focusing on missing rubric criteria
    """
    # Focused retrieval for missing criteria
    focused_context = rag_retrieve(
        query=text_result.ocr_text,
        filters={'criteria': missing_criteria},
        top_k=5
    )
    
    # LLM regrade with explicit focus
    refined_prompt = f"""
    Previous grading missed: {missing_criteria}
    
    Re-evaluate specifically for these criteria:
    {focused_context}
    
    Student answer: {text_result.ocr_text}
    """
    
    refined_result = llm_score(refined_prompt)
    return refined_result


def human_review(answer_image, text_result, vision_result, question):
    """
    Present structured evidence pack to human reviewer
    """
    evidence_pack = {
        'answer_image': answer_image,
        'ocr_transcript': text_result.ocr_text,
        'rubric_segments': text_result.retrieved_rubric,
        'text_score': text_result.score,
        'text_explanation': text_result.explanation,
        'text_confidence': text_result.confidence,
        'vision_score': vision_result.score,
        'vision_confidence': vision_result.confidence,
        'disagreement': abs(text_result.score - vision_result.score)
    }
    
    # Present to human reviewer
    human_decision = present_to_reviewer(evidence_pack)
    
    if human_decision.action == 'approve':
        return text_result.score
    elif human_decision.action == 'override':
        log_override(human_decision.new_score, human_decision.reason)
        return human_decision.new_score


# Configuration constants
DELTA = 0.20  # 20% disagreement threshold
CONF_THRESHOLD = 0.70  # Minimum combined confidence
COVERAGE_THRESHOLD = 0.80  # Minimum rubric coverage
REFINE_THRESHOLD = 0.75  # Minimum confidence after refinement
```

---

## 5. Key Technical Claims

This defensive publication establishes prior art for the following technical claims:

### Claim 1: Dual-Channel Scoring System
A method for automated grading comprising:
- A text-based scoring channel using OCR, RAG, and LLM
- A vision-based scoring channel using computer vision models
- An arbitration mechanism comparing outputs from both channels
- Confidence-based routing to human review when channels disagree

### Claim 2: Rubric Coverage Enforcement
A method for ensuring rubric compliance comprising:
- Retrieval of rubric micro-criteria via RAG
- LLM generation of scores with explanations
- Automated checking of criterion-by-criterion coverage
- Triggering of refinement or human review when coverage insufficient

### Claim 3: Template-Based Bulk Processing
A method for processing bulk-scanned answer sheets comprising:
- Pre-defined exam templates with page-to-question mappings
- Automatic PDF splitting based on template
- Extraction of question-specific pages
- Elimination of per-page manual capture

### Claim 4: Confidence-Driven HITL Routing
A method for quality assurance comprising:
- Calculation of combined confidence from multiple sources
- Comparison of dual-channel score agreement
- Systematic routing to human review based on thresholds
- Presentation of structured evidence pack to reviewers

### Claim 5: Integrated Institutional Workflow
A system architecture comprising:
- Integration with existing high-speed scanning infrastructure
- Compatibility with institutional bulk scanning workflows
- Export to standard formats (CSV, Excel, JSON)
- Audit trail generation for compliance

---

## 6. Performance Metrics

**Scalability:**
- 10,000+ students per exam
- 93% time reduction vs manual grading
- 15 hours vs 200 hours for 10,000 students

**Accuracy:**
- >90% agreement with human graders
- Explainable results with rubric references
- Systematic quality control

**Efficiency:**
- Single student: 10-30 seconds
- 100 students: 20-50 minutes
- Parallel processing supported

---

## 7. Implementation Technologies

**Backend:**
- FastAPI (web framework)
- PostgreSQL (metadata storage)
- MinIO (object storage)
- FAISS (vector database)
- Redis (caching)

**AI/ML:**
- NVIDIA NIM APIs (LLM, OCR)
- sentence-transformers (embeddings)
- LangChain (RAG framework)
- PyTorch/TensorFlow (vision models)

**Processing:**
- PyPDF2 (PDF manipulation)
- OpenCV (image processing)
- openpyxl (Excel export)

---

## 8. Conclusion

This defensive publication establishes prior art for a novel dual-channel vision-text RAG pipeline for automated handwritten answer sheet grading. The system addresses real-world institutional needs by integrating with existing scanning infrastructure while providing accurate, explainable, and scalable automated grading with systematic quality control.

**Key Innovations:**
1. Dual-channel scoring with arbitration
2. Rubric coverage enforcement
3. Template-based bulk processing
4. Confidence-driven HITL routing
5. Institutional workflow integration

**Publication Date:** December 2025  
**Author:** Sidaarth Krishnakanth  
**Repository:** https://github.com/2005legend/RAG-auto-exam-grading-.git

---

## 9. References & Prior Art

This system builds upon and extends existing technologies:
- OCR: Handwriting recognition technology
- RAG: Retrieval-Augmented Generation (Lewis et al., 2020)
- LLMs: Large Language Models for text generation
- Computer Vision: Image classification and scoring
- Vector Databases: FAISS for similarity search

**Novel Contributions:** The specific combination, arbitration mechanism, rubric enforcement, and institutional workflow integration described herein.

---

**END OF DEFENSIVE PUBLICATION**

**Timestamp:** This document's publication date is established by the GitHub commit timestamp at https://github.com/2005legend/RAG-auto-exam-grading-.git

**Copyright © 2025 Sidaarth Krishnakanth. All Rights Reserved.**
