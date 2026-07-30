//! ============================================================================
//! AetherMind Intermediate Representation (IR)
//! ============================================================================
//
// Production-grade compiler IR.
//
// Responsibilities:
//
// • Intermediate representation
// • Instruction definition
// • Operand management
// • Basic blocks
// • Control flow preparation
//
// Future:
//
// • SSA Form
// • MLIR compatibility
// • LLVM backend
// • ONNX import/export
// • JIT IR
//
// ============================================================================

use std::collections::HashMap;

/// IR instruction identifier.
pub type InstructionId = u64;

/// Basic block identifier.
pub type BlockId = u64;

/// Operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand {
    Register(u32),

    Immediate(i64),

    FloatImmediate(f64),

    Symbol(String),
}

/// IR instruction.
#[derive(Debug, Clone)]
pub struct Instruction {
    id: InstructionId,

    opcode: String,

    operands: Vec<Operand>,
}

impl Instruction {
    /// Creates a new instruction.
    pub fn new(id: InstructionId, opcode: impl Into<String>) -> Self {
        Self {
            id,

            opcode: opcode.into(),

            operands: Vec::new(),
        }
    }

    pub fn id(&self) -> InstructionId {
        self.id
    }

    pub fn opcode(&self) -> &str {
        &self.opcode
    }

    pub fn operands(&self) -> &[Operand] {
        &self.operands
    }

    pub fn add_operand(&mut self, operand: Operand) {
        self.operands.push(operand);
    }
}

/// Basic block.
#[derive(Debug, Clone)]
pub struct BasicBlock {
    id: BlockId,

    instructions: Vec<Instruction>,
}

impl BasicBlock {
    pub fn new(id: BlockId) -> Self {
        Self {
            id,

            instructions: Vec::new(),
        }
    }

    pub fn id(&self) -> BlockId {
        self.id
    }

    pub fn instructions(&self) -> &[Instruction] {
        &self.instructions
    }

    pub fn add_instruction(&mut self, instruction: Instruction) {
        self.instructions.push(instruction);
    }
}

/// Compiler intermediate representation.
#[derive(Debug, Default)]
pub struct IntermediateRepresentation {
    blocks: HashMap<BlockId, BasicBlock>,

    next_block: BlockId,

    next_instruction: InstructionId,
}

impl IntermediateRepresentation {
    /// Creates a new IR.
    pub fn new() -> Self {
        Self {
            blocks: HashMap::new(),

            next_block: 1,

            next_instruction: 1,
        }
    }

    /// Creates a new basic block.
    pub fn create_block(&mut self) -> BlockId {
        let id = self.next_block;

        self.next_block += 1;

        self.blocks.insert(id, BasicBlock::new(id));

        id
    }

    /// Returns a basic block.
    pub fn block(&self, id: BlockId) -> Option<&BasicBlock> {
        self.blocks.get(&id)
    }

    /// Returns a mutable basic block.
    pub fn block_mut(&mut self, id: BlockId) -> Option<&mut BasicBlock> {
        self.blocks.get_mut(&id)
    }

    /// Allocates the next instruction identifier.
    pub fn next_instruction_id(&mut self) -> InstructionId {
        let id = self.next_instruction;

        self.next_instruction += 1;

        id
    }

    /// Returns the number of basic blocks.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }
}
