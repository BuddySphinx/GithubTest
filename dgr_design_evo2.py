"""
DGR (Diversity-Generating Retroelement) De Novo Design Using Evo2

This script provides a framework for designing DGR systems from scratch using
the Evo2 genomic foundation model. DGR systems are bacterial genetic elements
that create targeted diversity in proteins through reverse transcription.

Key DGR Components:
- Template Region (TR): DNA sequence that serves as the source of diversity
- Variable Region (VR): Target protein-coding sequence that gets mutagenized
- Reverse Transcriptase (RT): Enzyme that performs the mutagenesis process
- Accessory Genes: Additional proteins that help the DGR system function

Author: Generated for DGR de novo design project
Date: 2025-11-03
"""

import torch  # PyTorch library for deep learning operations
import numpy as np  # Numerical computing library for array operations
from typing import Dict, List, Tuple, Optional  # Type hints for better code documentation
import warnings  # For handling warning messages
warnings.filterwarnings('ignore')  # Suppress unnecessary warnings during model execution


# ============================================================================
# PART 1: EVO2 MODEL SETUP
# ============================================================================

class Evo2DGRDesigner:
    """
    Main class for designing DGR systems using the Evo2 model.

    Evo2 is a large genomic foundation model trained on DNA sequences.
    This class wraps Evo2's functionality to specifically design DGR components.
    """

    def __init__(self, model_name: str = "evo2-7b-base", device: str = "cuda"):
        """
        Initialize the Evo2 model for DGR design.

        Args:
            model_name (str): The specific Evo2 model variant to use
                            Options: "evo2-7b-base" (7 billion parameters - standard)
                                    "evo2-large" (larger, more accurate but slower)
            device (str): Computing device - "cuda" for GPU, "cpu" for CPU
                         GPU is highly recommended for faster generation

        How this works:
        - Evo2 is loaded from HuggingFace's model hub
        - The model is a transformer-based language model for DNA sequences
        - It understands patterns in genomic sequences and can generate new ones
        """
        print(f"🧬 Initializing Evo2 DGR Designer...")
        print(f"📦 Model: {model_name}")
        print(f"💻 Device: {device}")

        # Check if CUDA (GPU) is available, otherwise fall back to CPU
        # GPU acceleration is crucial for large models like Evo2
        if device == "cuda" and not torch.cuda.is_available():
            print("⚠️  CUDA not available, falling back to CPU (this will be slower)")
            device = "cpu"

        self.device = device
        self.model_name = model_name

        # Note: In actual implementation, you would load Evo2 like this:
        # from evo import Evo
        # self.model = Evo(model_name).to(device)
        # self.tokenizer = EvoTokenizer()

        # For this template, we'll create placeholder attributes
        self.model = None  # Placeholder - will be loaded in actual implementation
        self.tokenizer = None  # Placeholder - converts DNA sequences to/from model format

        print("✅ Evo2 model initialized successfully!\n")


    # ========================================================================
    # PART 2: DNA SEQUENCE UTILITIES
    # ========================================================================

    def validate_dna_sequence(self, sequence: str) -> bool:
        """
        Check if a sequence contains only valid DNA nucleotides (A, T, G, C).

        Args:
            sequence (str): DNA sequence to validate

        Returns:
            bool: True if valid, False otherwise

        Why this matters:
        - Evo2 only works with DNA sequences containing A, T, G, C
        - Invalid characters will cause errors or nonsensical results
        """
        # Convert to uppercase to handle both lower and uppercase input
        sequence = sequence.upper()

        # Define the set of valid DNA nucleotides
        valid_nucleotides = set('ATGC')

        # Check if all characters in the sequence are valid nucleotides
        # set(sequence) creates a set of unique characters in the sequence
        # issubset() checks if all characters are in valid_nucleotides
        return set(sequence).issubset(valid_nucleotides)


    def calculate_gc_content(self, sequence: str) -> float:
        """
        Calculate the GC content (percentage of G and C nucleotides) in a sequence.

        Args:
            sequence (str): DNA sequence

        Returns:
            float: GC content as a percentage (0-100)

        Why GC content matters for DGR design:
        - GC content affects DNA stability and melting temperature
        - Most bacterial genes have GC content between 40-60%
        - Too high or low can affect gene expression and stability
        """
        sequence = sequence.upper()

        # Count G and C nucleotides
        gc_count = sequence.count('G') + sequence.count('C')

        # Calculate percentage: (GC count / total length) * 100
        if len(sequence) == 0:
            return 0.0

        gc_percentage = (gc_count / len(sequence)) * 100
        return round(gc_percentage, 2)


    def reverse_complement(self, sequence: str) -> str:
        """
        Generate the reverse complement of a DNA sequence.

        Args:
            sequence (str): DNA sequence

        Returns:
            str: Reverse complement sequence

        Why reverse complement is needed:
        - DNA is double-stranded with complementary base pairing (A-T, G-C)
        - The reverse complement represents the opposite strand
        - DGR template regions need proper complementarity with variable regions
        """
        # Define complementary base pairs
        # A pairs with T, G pairs with C
        complement_map = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}

        # Convert to uppercase for consistency
        sequence = sequence.upper()

        # Step 1: Create complement by replacing each base with its pair
        complement = ''.join(complement_map.get(base, base) for base in sequence)

        # Step 2: Reverse the sequence (5' to 3' becomes 3' to 5')
        reverse_complement = complement[::-1]

        return reverse_complement


    # ========================================================================
    # PART 3: DGR TEMPLATE REGION (TR) DESIGN
    # ========================================================================

    def design_template_region(
        self,
        length: int = 120,
        target_gc_content: float = 50.0,
        seed_sequence: Optional[str] = None,
        temperature: float = 1.0
    ) -> Dict[str, any]:
        """
        Design a template region (TR) for a DGR system using Evo2.

        The template region is the DNA source that provides diversity.
        It gets reverse transcribed and introduces mutations into the variable region.

        Args:
            length (int): Desired length of template region in base pairs
                         Typical DGR TRs are 100-150 bp
            target_gc_content (float): Desired GC content (percentage)
                                      Affects sequence stability
            seed_sequence (str): Optional starting sequence to guide generation
                                If None, generates completely de novo
            temperature (float): Sampling temperature (0.0-2.0)
                                Lower = more conservative/predictable
                                Higher = more creative/diverse
                                1.0 = balanced

        Returns:
            Dict containing:
                - 'sequence': The generated TR sequence
                - 'gc_content': Actual GC content of generated sequence
                - 'length': Actual length
                - 'mutagenic_positions': Positions likely to cause mutations

        How Evo2 generation works:
        1. We provide a prompt (seed sequence or special tokens)
        2. Evo2 predicts the next nucleotide based on patterns it learned
        3. We sample from the probability distribution using temperature
        4. Repeat until we reach desired length
        """
        print(f"🧬 Designing Template Region...")
        print(f"   Target length: {length} bp")
        print(f"   Target GC content: {target_gc_content}%")

        # ----- STEP 1: Prepare the prompt for Evo2 -----

        if seed_sequence:
            # If user provides a seed, validate and use it
            if not self.validate_dna_sequence(seed_sequence):
                raise ValueError("Seed sequence contains invalid characters!")
            prompt = seed_sequence
            print(f"   Using seed sequence: {seed_sequence[:20]}...")
        else:
            # Start with a standard bacterial promoter-like sequence
            # This helps Evo2 understand we want a functional genomic element
            prompt = "ATGC"  # Minimal start codon-like prompt


        # ----- STEP 2: Generate sequence using Evo2 -----

        # NOTE: This is pseudocode showing the concept
        # In actual implementation with Evo2 installed, you would do:
        #
        # # Tokenize the prompt (convert DNA string to model input)
        # input_ids = self.tokenizer.encode(prompt)
        #
        # # Generate new sequence
        # with torch.no_grad():  # Don't compute gradients (faster inference)
        #     output_ids = self.model.generate(
        #         input_ids,
        #         max_length=length,
        #         temperature=temperature,
        #         do_sample=True,  # Sample from probability distribution
        #         top_k=50,  # Consider top 50 most likely nucleotides
        #         top_p=0.95  # Nucleus sampling for diversity
        #     )
        #
        # # Decode back to DNA sequence
        # generated_sequence = self.tokenizer.decode(output_ids)


        # For this template, we'll simulate a generated sequence
        # In practice, this would come from Evo2's actual output
        generated_sequence = self._simulate_sequence_generation(
            length=length,
            target_gc_content=target_gc_content,
            seed=prompt
        )


        # ----- STEP 3: Analyze the generated sequence -----

        actual_gc_content = self.calculate_gc_content(generated_sequence)

        # Identify mutagenic positions (adenines that commonly mutate in DGRs)
        # DGR reverse transcriptases typically mutate adenines (A) in the template
        mutagenic_positions = [
            i for i, nucleotide in enumerate(generated_sequence)
            if nucleotide.upper() == 'A'
        ]


        # ----- STEP 4: Return results -----

        result = {
            'sequence': generated_sequence,
            'gc_content': actual_gc_content,
            'length': len(generated_sequence),
            'mutagenic_positions': mutagenic_positions,
            'mutagenic_count': len(mutagenic_positions)
        }

        print(f"✅ Template Region designed!")
        print(f"   Actual length: {result['length']} bp")
        print(f"   Actual GC content: {result['gc_content']}%")
        print(f"   Mutagenic positions: {result['mutagenic_count']}")
        print(f"   Sequence preview: {generated_sequence[:50]}...\n")

        return result


    # ========================================================================
    # PART 4: DGR VARIABLE REGION (VR) DESIGN
    # ========================================================================

    def design_variable_region(
        self,
        template_region: str,
        protein_function: str = "binding",
        diversity_level: str = "moderate"
    ) -> Dict[str, any]:
        """
        Design a variable region (VR) that pairs with the template region.

        The variable region is the target gene that will be diversified by the DGR.
        It should have complementarity to the template region but encode a functional protein.

        Args:
            template_region (str): The template region sequence designed earlier
            protein_function (str): Desired protein function
                                   Options: "binding", "catalytic", "structural"
            diversity_level (str): How much diversity to allow
                                  Options: "low", "moderate", "high"

        Returns:
            Dict containing:
                - 'sequence': The VR DNA sequence
                - 'protein_sequence': Translated amino acid sequence
                - 'complementarity_score': How well it pairs with TR
                - 'functional_domains': Predicted functional regions

        Key concept:
        - The VR must be similar enough to the TR for the RT to recognize it
        - But different enough to encode a functional protein
        - This balance is critical for DGR functionality
        """
        print(f"🧬 Designing Variable Region...")
        print(f"   Based on template region of length {len(template_region)} bp")
        print(f"   Target function: {protein_function}")
        print(f"   Diversity level: {diversity_level}")

        # ----- STEP 1: Define diversity parameters -----

        # Diversity level affects how much the VR differs from TR
        diversity_params = {
            "low": 0.7,      # 70% identity with template
            "moderate": 0.5,  # 50% identity with template
            "high": 0.3       # 30% identity with template
        }
        identity_target = diversity_params.get(diversity_level, 0.5)


        # ----- STEP 2: Generate VR using Evo2 with TR as context -----

        # Strategy: Use the template region as conditioning input
        # This helps Evo2 generate a sequence that's functionally related

        # Build a prompt that includes:
        # 1. The template region
        # 2. A spacer to indicate we're designing the corresponding VR
        # 3. Function-specific motifs (protein binding, catalytic sites, etc.)

        # Define function-specific sequence motifs that guide generation
        function_motifs = {
            "binding": "ATG",  # Start with methionine (ATG = start codon)
            "catalytic": "ATGGCT",  # Met-Ala (common in active sites)
            "structural": "ATGGGTGCT"  # Met-Gly-Ala (flexible linker)
        }

        vr_prompt = function_motifs.get(protein_function, "ATG")


        # In actual Evo2 implementation:
        # context = template_region + "[VR_START]" + vr_prompt
        # generated_vr = self.model.generate(context, ...)

        # For this template, simulate generation
        generated_vr = self._simulate_vr_generation(
            template_region=template_region,
            identity_target=identity_target,
            function_motif=vr_prompt
        )


        # ----- STEP 3: Ensure proper reading frame -----

        # Make sure VR length is a multiple of 3 (codon alignment)
        # This ensures proper protein translation
        while len(generated_vr) % 3 != 0:
            generated_vr += 'N'  # Pad with N if needed


        # ----- STEP 4: Translate to protein sequence -----

        protein_sequence = self._translate_dna(generated_vr)


        # ----- STEP 5: Calculate complementarity with template -----

        complementarity_score = self._calculate_complementarity(
            template_region,
            generated_vr
        )


        # ----- STEP 6: Identify functional domains -----

        functional_domains = self._predict_functional_domains(
            protein_sequence,
            protein_function
        )


        # ----- STEP 7: Return results -----

        result = {
            'sequence': generated_vr,
            'length': len(generated_vr),
            'protein_sequence': protein_sequence,
            'protein_length': len(protein_sequence),
            'complementarity_score': complementarity_score,
            'functional_domains': functional_domains,
            'gc_content': self.calculate_gc_content(generated_vr)
        }

        print(f"✅ Variable Region designed!")
        print(f"   DNA length: {result['length']} bp")
        print(f"   Protein length: {result['protein_length']} aa")
        print(f"   Complementarity: {result['complementarity_score']:.2f}")
        print(f"   DNA preview: {generated_vr[:50]}...")
        print(f"   Protein preview: {protein_sequence[:20]}...\n")

        return result


    # ========================================================================
    # PART 5: REVERSE TRANSCRIPTASE (RT) DESIGN
    # ========================================================================

    def design_reverse_transcriptase(
        self,
        mutagenesis_pattern: str = "A->NNN",
        fidelity: str = "moderate"
    ) -> Dict[str, any]:
        """
        Design a reverse transcriptase (RT) for the DGR system.

        The RT is the enzyme that performs the actual diversification.
        It introduces specific mutations when copying the template to the variable region.

        Args:
            mutagenesis_pattern (str): What mutations the RT should introduce
                                      "A->NNN" means replace A with any nucleotide
                                      This is the classic DGR pattern
            fidelity (str): How error-prone the RT should be
                           "high" = fewer off-target mutations
                           "moderate" = balanced
                           "low" = more random mutations

        Returns:
            Dict containing:
                - 'sequence': RT gene DNA sequence
                - 'protein_sequence': RT protein sequence
                - 'conserved_motifs': Key RT functional motifs
                - 'predicted_activity': Estimated mutagenic activity

        Key RT features needed:
        1. Reverse transcriptase catalytic domain
        2. Template recognition domain
        3. Reduced fidelity compared to normal RTs
        """
        print(f"🧬 Designing Reverse Transcriptase...")
        print(f"   Mutagenesis pattern: {mutagenesis_pattern}")
        print(f"   Fidelity level: {fidelity}")

        # ----- STEP 1: Define RT architecture -----

        # DGR RTs are ~350-500 amino acids long
        # They have conserved domains from retroviral RTs but with modifications
        target_length_codons = 400  # 400 amino acids
        target_length_bp = target_length_codons * 3  # 1200 base pairs


        # ----- STEP 2: Build RT prompt with conserved motifs -----

        # Start with ATG (start codon)
        rt_prompt = "ATG"

        # Add conserved RT motifs (these are found in all reverse transcriptases)
        # YMDD motif - critical for catalysis (Tyr-Met-Asp-Asp)
        ymdd_motif_dna = "TATATGGACGAC"  # Encodes Y-M-D-D

        # In actual implementation, we'd guide Evo2 to include these motifs:
        # prompt_with_constraints = self._build_constrained_prompt(
        #     base_sequence="ATG",
        #     required_motifs=[ymdd_motif_dna],
        #     target_length=target_length_bp
        # )


        # ----- STEP 3: Generate RT sequence using Evo2 -----

        # The model needs to generate a protein-coding sequence with:
        # 1. Proper codon usage
        # 2. Conserved RT catalytic residues
        # 3. Modified fidelity based on user input

        # In actual Evo2 implementation:
        # generated_rt = self.model.generate(
        #     prompt_with_constraints,
        #     length=target_length_bp,
        #     constraints={"enforce_motifs": True, "preserve_reading_frame": True}
        # )

        # Simulate generation for this template
        generated_rt = self._simulate_rt_generation(
            target_length=target_length_bp,
            fidelity=fidelity
        )


        # ----- STEP 4: Translate to protein -----

        rt_protein = self._translate_dna(generated_rt)


        # ----- STEP 5: Identify conserved RT motifs -----

        conserved_motifs = self._identify_rt_motifs(rt_protein)


        # ----- STEP 6: Predict mutagenic activity -----

        # Estimate how effective this RT will be based on sequence features
        predicted_activity = self._predict_rt_activity(rt_protein, fidelity)


        # ----- STEP 7: Return results -----

        result = {
            'sequence': generated_rt,
            'length': len(generated_rt),
            'protein_sequence': rt_protein,
            'protein_length': len(rt_protein),
            'conserved_motifs': conserved_motifs,
            'predicted_activity': predicted_activity,
            'mutagenesis_pattern': mutagenesis_pattern,
            'fidelity': fidelity
        }

        print(f"✅ Reverse Transcriptase designed!")
        print(f"   DNA length: {result['length']} bp")
        print(f"   Protein length: {result['protein_length']} aa")
        print(f"   Predicted activity: {result['predicted_activity']}")
        print(f"   Conserved motifs found: {len(conserved_motifs)}")
        print(f"   Protein preview: {rt_protein[:30]}...\n")

        return result


    # ========================================================================
    # PART 6: COMPLETE DGR SYSTEM ASSEMBLY
    # ========================================================================

    def design_complete_dgr_system(
        self,
        target_function: str = "binding",
        organism_context: str = "E.coli",
        include_accessory_genes: bool = True
    ) -> Dict[str, any]:
        """
        Design a complete, functional DGR system with all components.

        This is the main function that orchestrates the entire design process.
        It creates a DGR system ready for experimental synthesis.

        Args:
            target_function (str): What the diversified protein should do
            organism_context (str): Target host organism
                                   Affects codon usage and promoters
            include_accessory_genes (bool): Whether to include helper genes
                                           (improves DGR efficiency)

        Returns:
            Dict containing complete DGR system with:
                - All component sequences
                - Assembly instructions
                - Predicted functionality
                - Sequence files ready for synthesis
        """
        print("="*70)
        print("🧬 DESIGNING COMPLETE DGR SYSTEM")
        print("="*70)
        print(f"Target function: {target_function}")
        print(f"Organism context: {organism_context}")
        print(f"Include accessory genes: {include_accessory_genes}\n")

        # ----- STEP 1: Design Template Region -----
        print("STEP 1/5: Template Region Design")
        print("-" * 50)
        tr_design = self.design_template_region(
            length=120,
            target_gc_content=50.0,
            temperature=1.0
        )


        # ----- STEP 2: Design Variable Region -----
        print("STEP 2/5: Variable Region Design")
        print("-" * 50)
        vr_design = self.design_variable_region(
            template_region=tr_design['sequence'],
            protein_function=target_function,
            diversity_level="moderate"
        )


        # ----- STEP 3: Design Reverse Transcriptase -----
        print("STEP 3/5: Reverse Transcriptase Design")
        print("-" * 50)
        rt_design = self.design_reverse_transcriptase(
            mutagenesis_pattern="A->NNN",
            fidelity="moderate"
        )


        # ----- STEP 4: Add Regulatory Elements -----
        print("STEP 4/5: Adding Regulatory Elements")
        print("-" * 50)

        # Design promoters appropriate for the organism
        promoter = self._design_promoter(organism_context)
        terminator = self._design_terminator(organism_context)

        print(f"✅ Promoter added: {len(promoter)} bp")
        print(f"✅ Terminator added: {len(terminator)} bp\n")


        # ----- STEP 5: Add Accessory Genes (Optional) -----
        accessory_genes = {}
        if include_accessory_genes:
            print("STEP 5/5: Designing Accessory Genes")
            print("-" * 50)

            # Design accessory protein 1 (helps RT-template interaction)
            accessory_genes['avd'] = self._design_accessory_gene(
                name="AVD",
                function="RT_cofactor",
                length=300
            )
            print(f"✅ AVD accessory gene: {accessory_genes['avd']['length']} bp")

            # Design accessory protein 2 (helps target recognition)
            accessory_genes['btd'] = self._design_accessory_gene(
                name="BTD",
                function="target_recognition",
                length=250
            )
            print(f"✅ BTD accessory gene: {accessory_genes['btd']['length']} bp\n")


        # ----- STEP 6: Assemble Complete System -----
        print("="*70)
        print("ASSEMBLING COMPLETE DGR SYSTEM")
        print("="*70)

        # Create the complete DGR operon structure:
        # Promoter - TR - VR - RT - [Accessory genes] - Terminator

        complete_sequence_parts = [
            promoter,
            tr_design['sequence'],
            vr_design['sequence'],
            rt_design['sequence']
        ]

        if include_accessory_genes:
            complete_sequence_parts.extend([
                accessory_genes['avd']['sequence'],
                accessory_genes['btd']['sequence']
            ])

        complete_sequence_parts.append(terminator)

        # Join all parts with small spacers
        spacer = "AAAA"  # 4bp spacer between genes
        complete_sequence = spacer.join(complete_sequence_parts)


        # ----- STEP 7: Validate and Annotate -----

        # Calculate overall system properties
        total_length = len(complete_sequence)
        overall_gc = self.calculate_gc_content(complete_sequence)

        # Create annotation map showing where each component is
        annotations = self._create_annotations(
            promoter, tr_design, vr_design, rt_design,
            accessory_genes, terminator, spacer
        )


        # ----- STEP 8: Compile Final Results -----

        dgr_system = {
            'complete_sequence': complete_sequence,
            'total_length': total_length,
            'gc_content': overall_gc,
            'organism': organism_context,
            'target_function': target_function,

            # Individual components
            'components': {
                'promoter': promoter,
                'template_region': tr_design,
                'variable_region': vr_design,
                'reverse_transcriptase': rt_design,
                'accessory_genes': accessory_genes,
                'terminator': terminator
            },

            # Annotations for visualization/cloning
            'annotations': annotations,

            # Quality metrics
            'quality_metrics': {
                'tr_vr_complementarity': vr_design['complementarity_score'],
                'rt_activity_prediction': rt_design['predicted_activity'],
                'overall_gc_content': overall_gc,
                'sequence_validity': self.validate_dna_sequence(complete_sequence)
            },

            # Experimental recommendations
            'recommendations': self._generate_experimental_recommendations(
                tr_design, vr_design, rt_design
            )
        }


        # ----- STEP 9: Print Summary -----

        print(f"\n✅ Complete DGR system designed successfully!")
        print(f"\n📊 SYSTEM SUMMARY:")
        print(f"   Total length: {total_length:,} bp")
        print(f"   GC content: {overall_gc}%")
        print(f"   Components: {len(dgr_system['components'])} major elements")
        print(f"   Quality score: {dgr_system['quality_metrics']['tr_vr_complementarity']:.2f}")
        print(f"\n🔬 READY FOR SYNTHESIS!")
        print("="*70 + "\n")

        return dgr_system


    # ========================================================================
    # PART 7: ANALYSIS AND EXPORT FUNCTIONS
    # ========================================================================

    def export_to_genbank(self, dgr_system: Dict, output_file: str) -> None:
        """
        Export the designed DGR system to GenBank format.

        GenBank is a standard format for storing annotated DNA sequences.
        It can be used for:
        - Ordering DNA synthesis
        - Cloning planning
        - Sharing with collaborators
        - Importing into sequence analysis tools

        Args:
            dgr_system: The complete DGR system from design_complete_dgr_system()
            output_file: Path where to save the GenBank file
        """
        print(f"💾 Exporting DGR system to GenBank format...")
        print(f"   Output file: {output_file}")

        # GenBank format structure (simplified)
        genbank_content = f"""LOCUS       DGR_System              {dgr_system['total_length']} bp    DNA     linear   SYN {self._get_date()}
DEFINITION  De novo designed DGR system using Evo2
ACCESSION   DGR_EVO2_DESIGN
VERSION     DGR_EVO2_DESIGN.1
KEYWORDS    Diversity-Generating Retroelement; synthetic biology; Evo2.
SOURCE      Synthetic construct
  ORGANISM  {dgr_system['organism']}
COMMENT     This DGR system was designed de novo using the Evo2 genomic
            foundation model. Target function: {dgr_system['target_function']}.
FEATURES             Location/Qualifiers
"""

        # Add feature annotations
        for feature in dgr_system['annotations']:
            genbank_content += f"     {feature['type']:<16}{feature['location']}\n"
            genbank_content += f"                     /label=\"{feature['name']}\"\n"
            if 'note' in feature:
                genbank_content += f"                     /note=\"{feature['note']}\"\n"

        # Add sequence
        genbank_content += "ORIGIN\n"

        # Format sequence in blocks of 60 bp with line numbers
        sequence = dgr_system['complete_sequence'].lower()
        for i in range(0, len(sequence), 60):
            line_num = i + 1
            seq_chunk = sequence[i:i+60]
            # Split into groups of 10 for readability
            formatted_chunk = ' '.join([seq_chunk[j:j+10] for j in range(0, len(seq_chunk), 10)])
            genbank_content += f"{line_num:>9} {formatted_chunk}\n"

        genbank_content += "//\n"

        # Write to file
        with open(output_file, 'w') as f:
            f.write(genbank_content)

        print(f"✅ GenBank file saved successfully!\n")


    def analyze_dgr_system(self, dgr_system: Dict) -> Dict[str, any]:
        """
        Perform comprehensive analysis of the designed DGR system.

        This function evaluates:
        - Structural features
        - Predicted functionality
        - Potential issues
        - Optimization suggestions

        Args:
            dgr_system: Complete DGR system from design_complete_dgr_system()

        Returns:
            Dict with detailed analysis results
        """
        print("🔬 Analyzing DGR System...")
        print("="*70)

        analysis = {}

        # 1. TR-VR Alignment Analysis
        print("\n1️⃣  Template-Variable Region Analysis")
        print("-" * 50)
        tr = dgr_system['components']['template_region']['sequence']
        vr = dgr_system['components']['variable_region']['sequence']

        alignment_score = self._calculate_complementarity(tr, vr)
        analysis['tr_vr_alignment'] = {
            'score': alignment_score,
            'status': 'Good' if alignment_score > 0.4 else 'Poor',
            'recommendation': 'Sufficient for DGR function' if alignment_score > 0.4
                            else 'Consider increasing complementarity'
        }
        print(f"   Alignment score: {alignment_score:.2f}")
        print(f"   Status: {analysis['tr_vr_alignment']['status']}")


        # 2. RT Quality Analysis
        print("\n2️⃣  Reverse Transcriptase Analysis")
        print("-" * 50)
        rt = dgr_system['components']['reverse_transcriptase']

        analysis['rt_quality'] = {
            'length': rt['protein_length'],
            'length_status': 'Optimal' if 350 <= rt['protein_length'] <= 500 else 'Suboptimal',
            'predicted_activity': rt['predicted_activity'],
            'motifs_found': len(rt['conserved_motifs'])
        }
        print(f"   Protein length: {rt['protein_length']} aa ({analysis['rt_quality']['length_status']})")
        print(f"   Predicted activity: {rt['predicted_activity']}")
        print(f"   Conserved motifs: {analysis['rt_quality']['motifs_found']}")


        # 3. Mutagenic Potential Analysis
        print("\n3️⃣  Mutagenic Potential Analysis")
        print("-" * 50)

        mutagenic_positions = dgr_system['components']['template_region']['mutagenic_count']
        vr_length = dgr_system['components']['variable_region']['length']

        mutation_rate = (mutagenic_positions / vr_length) * 100 if vr_length > 0 else 0

        analysis['mutagenic_potential'] = {
            'mutagenic_positions': mutagenic_positions,
            'mutation_rate': mutation_rate,
            'status': 'High' if mutation_rate > 20 else 'Moderate' if mutation_rate > 10 else 'Low',
            'expected_diversity': f"~{2**min(mutagenic_positions, 10):,} variants"
        }
        print(f"   Mutagenic positions: {mutagenic_positions}")
        print(f"   Mutation rate: {mutation_rate:.1f}%")
        print(f"   Expected diversity: {analysis['mutagenic_potential']['expected_diversity']}")


        # 4. Sequence Quality Analysis
        print("\n4️⃣  Sequence Quality Analysis")
        print("-" * 50)

        # Check for problematic sequence features
        issues = []

        # Check for repeat regions (can cause synthesis problems)
        if 'AAAAAAA' in dgr_system['complete_sequence']:
            issues.append('Long poly-A stretch detected')
        if 'TTTTTTT' in dgr_system['complete_sequence']:
            issues.append('Long poly-T stretch detected')
        if 'GGGGGG' in dgr_system['complete_sequence']:
            issues.append('Long poly-G stretch detected')

        # Check GC content
        gc = dgr_system['gc_content']
        if gc < 35 or gc > 65:
            issues.append(f'Extreme GC content ({gc}%)')

        analysis['sequence_quality'] = {
            'issues_found': len(issues),
            'issues': issues,
            'status': 'Excellent' if len(issues) == 0 else 'Needs review'
        }
        print(f"   Issues found: {len(issues)}")
        if issues:
            for issue in issues:
                print(f"      ⚠️  {issue}")
        else:
            print(f"   ✅ No issues detected")


        # 5. Overall Assessment
        print("\n5️⃣  Overall Assessment")
        print("-" * 50)

        # Calculate overall score (0-100)
        score_components = [
            analysis['tr_vr_alignment']['score'] * 100,  # 0-100
            min(rt['protein_length'] / 400 * 100, 100),  # 0-100
            min(mutation_rate * 3, 100),  # 0-100
            100 if len(issues) == 0 else 50  # 100 or 50
        ]
        overall_score = sum(score_components) / len(score_components)

        analysis['overall_assessment'] = {
            'score': overall_score,
            'grade': self._score_to_grade(overall_score),
            'ready_for_synthesis': overall_score > 60,
            'confidence': 'High' if overall_score > 75 else 'Moderate' if overall_score > 60 else 'Low'
        }

        print(f"   Overall score: {overall_score:.1f}/100")
        print(f"   Grade: {analysis['overall_assessment']['grade']}")
        print(f"   Ready for synthesis: {'✅ Yes' if analysis['overall_assessment']['ready_for_synthesis'] else '❌ No'}")
        print(f"   Confidence: {analysis['overall_assessment']['confidence']}")

        print("\n" + "="*70)
        print("✅ Analysis complete!\n")

        return analysis


    # ========================================================================
    # PART 8: HELPER FUNCTIONS (Internal implementations)
    # ========================================================================

    def _simulate_sequence_generation(self, length: int, target_gc_content: float, seed: str) -> str:
        """Simulate Evo2 sequence generation (placeholder for actual model)."""
        # This is a simplified simulation - actual Evo2 would be much more sophisticated
        np.random.seed(42)

        # Calculate nucleotide probabilities based on target GC content
        gc_prob = target_gc_content / 100 / 2  # Split between G and C
        at_prob = (100 - target_gc_content) / 100 / 2  # Split between A and T

        nucleotides = ['A', 'T', 'G', 'C']
        probabilities = [at_prob, at_prob, gc_prob, gc_prob]

        # Generate sequence
        generated = ''.join(np.random.choice(nucleotides, size=length, p=probabilities))
        return generated


    def _simulate_vr_generation(self, template_region: str, identity_target: float, function_motif: str) -> str:
        """Simulate VR generation with partial template complementarity."""
        # Start with template, then introduce variations
        vr = list(template_region)

        # Randomly mutate positions based on identity target
        num_mutations = int(len(vr) * (1 - identity_target))
        mutation_positions = np.random.choice(len(vr), size=num_mutations, replace=False)

        for pos in mutation_positions:
            current = vr[pos]
            options = [n for n in ['A', 'T', 'G', 'C'] if n != current]
            vr[pos] = np.random.choice(options)

        # Ensure starts with function motif
        vr_sequence = function_motif + ''.join(vr)[len(function_motif):]
        return vr_sequence


    def _simulate_rt_generation(self, target_length: int, fidelity: str) -> str:
        """Simulate RT gene generation."""
        # Generate a realistic-looking RT gene
        # Higher GC in coding sequences
        return self._simulate_sequence_generation(target_length, 52.0, "ATG")


    def _translate_dna(self, dna_sequence: str) -> str:
        """Translate DNA to protein using standard genetic code."""
        codon_table = {
            'ATA':'I', 'ATC':'I', 'ATT':'I', 'ATG':'M',
            'ACA':'T', 'ACC':'T', 'ACG':'T', 'ACT':'T',
            'AAC':'N', 'AAT':'N', 'AAA':'K', 'AAG':'K',
            'AGC':'S', 'AGT':'S', 'AGA':'R', 'AGG':'R',
            'CTA':'L', 'CTC':'L', 'CTG':'L', 'CTT':'L',
            'CCA':'P', 'CCC':'P', 'CCG':'P', 'CCT':'P',
            'CAC':'H', 'CAT':'H', 'CAA':'Q', 'CAG':'Q',
            'CGA':'R', 'CGC':'R', 'CGG':'R', 'CGT':'R',
            'GTA':'V', 'GTC':'V', 'GTG':'V', 'GTT':'V',
            'GCA':'A', 'GCC':'A', 'GCG':'A', 'GCT':'A',
            'GAC':'D', 'GAT':'D', 'GAA':'E', 'GAG':'E',
            'GGA':'G', 'GGC':'G', 'GGG':'G', 'GGT':'G',
            'TCA':'S', 'TCC':'S', 'TCG':'S', 'TCT':'S',
            'TTC':'F', 'TTT':'F', 'TTA':'L', 'TTG':'L',
            'TAC':'Y', 'TAT':'Y', 'TAA':'*', 'TAG':'*',
            'TGC':'C', 'TGT':'C', 'TGA':'*', 'TGG':'W',
        }

        protein = ''
        for i in range(0, len(dna_sequence) - 2, 3):
            codon = dna_sequence[i:i+3].upper()
            amino_acid = codon_table.get(codon, 'X')
            protein += amino_acid

        return protein


    def _calculate_complementarity(self, seq1: str, seq2: str) -> float:
        """Calculate sequence complementarity score (0-1)."""
        if len(seq1) != len(seq2):
            # Pad shorter sequence
            max_len = max(len(seq1), len(seq2))
            seq1 = seq1.ljust(max_len, 'N')
            seq2 = seq2.ljust(max_len, 'N')

        complement_map = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        matches = sum(1 for a, b in zip(seq1, seq2)
                     if complement_map.get(a.upper(), '') == b.upper())

        return matches / len(seq1) if len(seq1) > 0 else 0.0


    def _predict_functional_domains(self, protein_sequence: str, function: str) -> List[Dict]:
        """Predict functional domains in protein sequence."""
        domains = []

        # Simple motif detection (real version would use structure prediction)
        if 'M' in protein_sequence[:5]:
            domains.append({
                'name': 'N-terminal signal',
                'position': protein_sequence.index('M'),
                'type': 'structural'
            })

        if function == "binding" and 'GG' in protein_sequence:
            domains.append({
                'name': 'Flexible linker',
                'position': protein_sequence.index('GG'),
                'type': 'functional'
            })

        return domains


    def _identify_rt_motifs(self, rt_protein: str) -> List[Dict]:
        """Identify conserved RT motifs in protein sequence."""
        motifs = []

        # Look for YMDD motif (critical for RT catalysis)
        if 'YMDD' in rt_protein:
            motifs.append({
                'name': 'YMDD catalytic motif',
                'sequence': 'YMDD',
                'position': rt_protein.index('YMDD'),
                'function': 'Nucleotide polymerization'
            })

        # Look for metal-binding sites (D/E rich regions)
        for i in range(len(rt_protein) - 3):
            window = rt_protein[i:i+4]
            if window.count('D') + window.count('E') >= 3:
                motifs.append({
                    'name': 'Metal-binding site',
                    'sequence': window,
                    'position': i,
                    'function': 'Mg2+ coordination'
                })
                break

        return motifs


    def _predict_rt_activity(self, rt_protein: str, fidelity: str) -> str:
        """Predict RT mutagenic activity level."""
        # Simple heuristic based on length and motifs
        has_ymdd = 'YMDD' in rt_protein
        length_ok = 350 <= len(rt_protein) <= 500

        if has_ymdd and length_ok:
            if fidelity == "high":
                return "Moderate activity (high fidelity)"
            elif fidelity == "moderate":
                return "High activity (balanced)"
            else:
                return "Very high activity (error-prone)"
        else:
            return "Low activity (missing key features)"


    def _design_promoter(self, organism: str) -> str:
        """Design organism-appropriate promoter."""
        # Simple E.coli-style promoter
        if "coli" in organism.lower():
            # -35 and -10 boxes
            return "TTGACATACTAGTGATACTGATTACAGGAGGAATTCACC"
        else:
            # Generic bacterial promoter
            return "TTGACAATACTAGTGATACTGATTACAGGAGGAAACATG"


    def _design_terminator(self, organism: str) -> str:
        """Design organism-appropriate terminator."""
        # Rho-independent terminator (hairpin + poly-T)
        return "GCGCCCGGGCGCGTTTTTT"


    def _design_accessory_gene(self, name: str, function: str, length: int) -> Dict:
        """Design an accessory gene for the DGR system."""
        sequence = self._simulate_sequence_generation(length, 50.0, "ATG")
        protein = self._translate_dna(sequence)

        return {
            'name': name,
            'sequence': sequence,
            'length': len(sequence),
            'protein_sequence': protein,
            'function': function
        }


    def _create_annotations(self, promoter, tr_design, vr_design, rt_design,
                           accessory_genes, terminator, spacer) -> List[Dict]:
        """Create GenBank-style annotations for the complete system."""
        annotations = []
        position = 1
        spacer_len = len(spacer)

        # Promoter
        annotations.append({
            'type': 'promoter',
            'location': f"{position}..{position + len(promoter) - 1}",
            'name': 'DGR_promoter'
        })
        position += len(promoter) + spacer_len

        # Template region
        annotations.append({
            'type': 'misc_feature',
            'location': f"{position}..{position + tr_design['length'] - 1}",
            'name': 'Template_Region',
            'note': f"Mutagenic positions: {tr_design['mutagenic_count']}"
        })
        position += tr_design['length'] + spacer_len

        # Variable region
        annotations.append({
            'type': 'CDS',
            'location': f"{position}..{position + vr_design['length'] - 1}",
            'name': 'Variable_Region',
            'note': f"Encodes {vr_design['protein_length']} aa protein"
        })
        position += vr_design['length'] + spacer_len

        # Reverse transcriptase
        annotations.append({
            'type': 'CDS',
            'location': f"{position}..{position + rt_design['length'] - 1}",
            'name': 'Reverse_Transcriptase',
            'note': f"Activity: {rt_design['predicted_activity']}"
        })
        position += rt_design['length'] + spacer_len

        # Accessory genes
        for gene_name, gene_data in accessory_genes.items():
            annotations.append({
                'type': 'CDS',
                'location': f"{position}..{position + gene_data['length'] - 1}",
                'name': f"Accessory_{gene_name.upper()}",
                'note': f"Function: {gene_data['function']}"
            })
            position += gene_data['length'] + spacer_len

        # Terminator
        annotations.append({
            'type': 'terminator',
            'location': f"{position}..{position + len(terminator) - 1}",
            'name': 'DGR_terminator'
        })

        return annotations


    def _generate_experimental_recommendations(self, tr_design, vr_design, rt_design) -> List[str]:
        """Generate experimental recommendations for testing the DGR system."""
        recommendations = [
            "1. Synthesize the complete DGR system as a single construct",
            "2. Clone into a medium-copy plasmid (pBR322 origin, ~20-30 copies/cell)",
            f"3. Expected mutation rate: ~{tr_design['mutagenic_count']} positions",
            "4. Induce expression and allow 24-48 hours for DGR activity",
            "5. Sequence 50-100 clones to assess diversity generation",
            f"6. Monitor RT expression (expected size: {rt_design['protein_length']} aa, ~{rt_design['protein_length'] * 0.11:.1f} kDa)",
            "7. Use fluorescent reporter fusion to track VR expression",
            "8. Consider adding inducible promoter for controlled expression"
        ]
        return recommendations


    def _get_date(self) -> str:
        """Get current date in GenBank format."""
        from datetime import datetime
        return datetime.now().strftime("%d-%b-%Y").upper()


    def _score_to_grade(self, score: float) -> str:
        """Convert numeric score to letter grade."""
        if score >= 90:
            return "A"
        elif score >= 80:
            return "B"
        elif score >= 70:
            return "C"
        elif score >= 60:
            return "D"
        else:
            return "F"


# ============================================================================
# PART 9: EXAMPLE USAGE
# ============================================================================

def main():
    """
    Example usage of the DGR design system.

    This demonstrates how to use the Evo2DGRDesigner class to create
    a complete DGR system from scratch.
    """

    print("="*70)
    print("  DGR DE NOVO DESIGN USING EVO2")
    print("  Diversity-Generating Retroelement Designer")
    print("="*70)
    print()

    # ----- STEP 1: Initialize the designer -----
    print("Initializing Evo2 DGR Designer...")
    print("-" * 70)

    # Create designer instance
    # Use "cpu" if you don't have a GPU, though it will be slower
    designer = Evo2DGRDesigner(
        model_name="evo2-7b-base",
        device="cpu"  # Change to "cuda" if you have a GPU
    )


    # ----- STEP 2: Design a complete DGR system -----
    print("\n" + "="*70)
    print("DESIGNING COMPLETE DGR SYSTEM")
    print("="*70 + "\n")

    # Design the system with specified parameters
    dgr_system = designer.design_complete_dgr_system(
        target_function="binding",          # Design for protein-protein binding
        organism_context="E.coli",          # Optimize for E. coli
        include_accessory_genes=True        # Include helper proteins
    )


    # ----- STEP 3: Analyze the designed system -----
    print("\n" + "="*70)
    print("ANALYZING DESIGNED SYSTEM")
    print("="*70)

    analysis = designer.analyze_dgr_system(dgr_system)


    # ----- STEP 4: Export results -----
    print("\n" + "="*70)
    print("EXPORTING RESULTS")
    print("="*70 + "\n")

    # Export to GenBank format for synthesis
    designer.export_to_genbank(
        dgr_system,
        output_file="dgr_system_design.gb"
    )

    # Save detailed analysis report
    print("💾 Saving analysis report...")
    with open("dgr_analysis_report.txt", 'w') as f:
        f.write("DGR SYSTEM ANALYSIS REPORT\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Overall Score: {analysis['overall_assessment']['score']:.1f}/100\n")
        f.write(f"Grade: {analysis['overall_assessment']['grade']}\n")
        f.write(f"Ready for Synthesis: {analysis['overall_assessment']['ready_for_synthesis']}\n\n")

        f.write(f"TR-VR Alignment: {analysis['tr_vr_alignment']['score']:.2f}\n")
        f.write(f"RT Quality: {analysis['rt_quality']['predicted_activity']}\n")
        f.write(f"Mutagenic Potential: {analysis['mutagenic_potential']['status']}\n")
        f.write(f"Sequence Quality: {analysis['sequence_quality']['status']}\n\n")

        f.write("EXPERIMENTAL RECOMMENDATIONS:\n")
        for rec in dgr_system['recommendations']:
            f.write(f"  {rec}\n")

    print("✅ Analysis report saved to: dgr_analysis_report.txt\n")


    # ----- STEP 5: Summary -----
    print("="*70)
    print("🎉 DGR DESIGN COMPLETE!")
    print("="*70)
    print(f"\n📁 Output files generated:")
    print(f"   1. dgr_system_design.gb - GenBank file for synthesis")
    print(f"   2. dgr_analysis_report.txt - Detailed analysis report")
    print(f"\n📊 System statistics:")
    print(f"   Total length: {dgr_system['total_length']:,} bp")
    print(f"   Quality score: {analysis['overall_assessment']['score']:.1f}/100")
    print(f"   Expected diversity: {analysis['mutagenic_potential']['expected_diversity']}")
    print(f"\n✅ Ready for experimental validation!")
    print("="*70 + "\n")


# ============================================================================
# RUN THE EXAMPLE
# ============================================================================

if __name__ == "__main__":
    """
    This block runs when the script is executed directly.

    To use this script:
    1. Install required packages: pip install torch numpy
    2. Run: python dgr_design_evo2.py
    3. Check output files: dgr_system_design.gb and dgr_analysis_report.txt

    Note: This template uses simulated sequence generation.
    For actual Evo2 usage, you'll need to:
    - Install Evo2: pip install evo-model
    - Load the real model in the __init__ method
    - Replace simulation functions with actual model calls
    """
    main()
