#include "cpu_common.h"

/* 每条指令依次经过六个阶段，阶段之间通过 CPU 中的暂存值传递数据。 */
void fetch(CPU *cpu)
{
    uint64_t byte0 = read_mem(cpu, cpu->pc, 1);
    if (cpu->stat != AOK) return;
    cpu->icode = (int)(byte0 >> 4);
    cpu->ifun = (int)(byte0 & 15);

    /* 不同主操作码允许的功能码范围不同。 */
    switch (cpu->icode) {
    case I_RRMOVQ:
    case I_JMP:
        if (cpu->ifun > 6) cpu->stat = INS;
        break;
    case I_ALU:
        if (cpu->ifun > 3) cpu->stat = INS;
        break;
    case I_HALT:
    case I_NOP:
    case I_IRMOVQ:
    case I_RMMOVQ:
    case I_MRMOVQ:
    case I_CALL:
    case I_RET:
    case I_PUSHQ:
    case I_POPQ:
        if (cpu->ifun != 0) cpu->stat = INS;
        break;
    default:
        cpu->stat = INS;
        break;
    }
    if (cpu->stat != AOK) return;
    if (cpu->icode == I_HALT) {
        cpu->stat = HLT;
        return;
    }

    cpu->rA = cpu->rB = RNONE;
    cpu->valC = 0;
    cpu->valP = cpu->pc + 1;

    int has_registers = cpu->icode == I_RRMOVQ || cpu->icode == I_IRMOVQ ||
                        cpu->icode == I_RMMOVQ || cpu->icode == I_MRMOVQ ||
                        cpu->icode == I_ALU || cpu->icode == I_PUSHQ ||
                        cpu->icode == I_POPQ;
    if (has_registers) {
        uint64_t registers = read_mem(cpu, cpu->valP, 1);
        if (cpu->stat != AOK) return;
        cpu->rA = (int)(registers >> 4);
        cpu->rB = (int)(registers & 15);
        cpu->valP++;

        int valid;
        if (cpu->icode == I_IRMOVQ)
            valid = cpu->rA == RNONE && cpu->rB < RNONE;
        else if (cpu->icode == I_PUSHQ || cpu->icode == I_POPQ)
            valid = cpu->rA < RNONE && cpu->rB == RNONE;
        else if (cpu->icode == I_RMMOVQ || cpu->icode == I_MRMOVQ)
            /* RNONE 作为基址表示无基址寄存器的绝对寻址。 */
            valid = cpu->rA < RNONE;
        else
            valid = cpu->rA < RNONE && cpu->rB < RNONE;
        if (!valid) {
            cpu->stat = INS;
            return;
        }
    }

    if (cpu->icode == I_IRMOVQ || cpu->icode == I_RMMOVQ ||
        cpu->icode == I_MRMOVQ || cpu->icode == I_JMP ||
        cpu->icode == I_CALL) {
        cpu->valC = read_mem(cpu, cpu->valP, 8);
        if (cpu->stat != AOK) return;
        cpu->valP += 8;
    }
}

void decode(CPU *cpu)
{
    int srcA = RNONE, srcB = RNONE;
    switch (cpu->icode) {
    case I_RRMOVQ:
    case I_RMMOVQ:
    case I_ALU:
    case I_PUSHQ:
        srcA = cpu->rA;
        break;
    case I_POPQ:
    case I_RET:
        srcA = RSP;
        break;
    default:
        break;
    }
    switch (cpu->icode) {
    case I_RMMOVQ:
    case I_MRMOVQ:
    case I_ALU:
        srcB = cpu->rB;
        break;
    case I_PUSHQ:
    case I_POPQ:
    case I_CALL:
    case I_RET:
        srcB = RSP;
        break;
    default:
        break;
    }
    cpu->valA = srcA == RNONE ? 0 : cpu->reg[srcA];
    cpu->valB = srcB == RNONE ? 0 : cpu->reg[srcB];
}

void execute(CPU *cpu)
{
    /* uint64_t 运算按模 2^64 回绕，避免 C 的有符号溢出。 */
    cpu->valE = 0;
    cpu->cnd = 0;
    switch (cpu->icode) {
    case I_RRMOVQ:
        cpu->valE = cpu->valA;
        cpu->cnd = check_cond(cpu, cpu->ifun);
        break;
    case I_IRMOVQ:
        cpu->valE = cpu->valC;
        break;
    case I_RMMOVQ:
    case I_MRMOVQ:
        cpu->valE = cpu->valB + cpu->valC;
        break;
    case I_ALU: {
        uint64_t a = cpu->valA, b = cpu->valB;
        cpu->of = 0;
        switch (cpu->ifun) {
        case 0:
            cpu->valE = b + a;
            cpu->of = (int)((~(b ^ a) & (b ^ cpu->valE)) >> 63);
            break;
        case 1:
            cpu->valE = b - a;
            cpu->of = (int)(((b ^ a) & (b ^ cpu->valE)) >> 63);
            break;
        case 2:
            cpu->valE = b & a;
            break;
        case 3:
            cpu->valE = b ^ a;
            break;
        }
        cpu->zf = cpu->valE == 0;
        cpu->sf = (int)(cpu->valE >> 63);
        break;
    }
    case I_JMP:
        cpu->cnd = check_cond(cpu, cpu->ifun);
        break;
    case I_CALL:
    case I_PUSHQ:
        cpu->valE = cpu->valB - 8;
        break;
    case I_RET:
    case I_POPQ:
        cpu->valE = cpu->valB + 8;
        break;
    default:
        break;
    }
}

void memory_stage(CPU *cpu)
{
    cpu->valM = 0;
    switch (cpu->icode) {
    case I_RMMOVQ:
    case I_PUSHQ:
        /* pushq %rsp 写入译码时取得的旧值。 */
        write_mem(cpu, cpu->valE, 8, cpu->valA);
        break;
    case I_CALL:
        write_mem(cpu, cpu->valE, 8, cpu->valP);
        break;
    case I_MRMOVQ:
        cpu->valM = read_mem(cpu, cpu->valE, 8);
        break;
    case I_RET:
    case I_POPQ:
        cpu->valM = read_mem(cpu, cpu->valA, 8);
        break;
    default:
        break;
    }
}

void write_back(CPU *cpu)
{
    int dstE = RNONE, dstM = RNONE;
    switch (cpu->icode) {
    case I_RRMOVQ:
        if (cpu->cnd) dstE = cpu->rB;
        break;
    case I_IRMOVQ:
    case I_ALU:
        dstE = cpu->rB;
        break;
    case I_MRMOVQ:
        dstM = cpu->rA;
        break;
    case I_CALL:
    case I_RET:
    case I_PUSHQ:
        dstE = RSP;
        break;
    case I_POPQ:
        dstE = RSP;
        dstM = cpu->rA;
        break;
    default:
        break;
    }
    /* 先写 ALU 结果，再写内存结果：popq %rsp 的弹出值必须优先。 */
    if (dstE != RNONE) cpu->reg[dstE] = cpu->valE;
    if (dstM != RNONE) cpu->reg[dstM] = cpu->valM;
}

void update_pc(CPU *cpu)
{
    switch (cpu->icode) {
    case I_CALL:
        cpu->pc = cpu->valC;
        break;
    case I_JMP:
        cpu->pc = cpu->cnd ? cpu->valC : cpu->valP;
        break;
    case I_RET:
        cpu->pc = cpu->valM;
        break;
    default:
        cpu->pc = cpu->valP;
        break;
    }
}
