/*************************************************************************
 * SPDX-FileCopyrightText: Copyright 2019-2020 Alibaba Group Holding Limited and/or its affiliates.
 * SPDX-FileCopyrightText: Modifications Copyright (c) 2026 T-Head (Shanghai) Semiconductor Co., Ltd. All rights reserved.
 * SPDX-License-Identifier: BSD-2-Clause AND Apache-2.0
 *
 * Hardware layouts follow ali-rdma-core v1.3.9, providers/fic2/fic2_hw.h,
 * commit a5957b7d050ea6c9a79897a11210a0db0c7e7272 (GPL-2.0 OR BSD-2-Clause).
 * The CQE raw-word view also appears in SailSHMEM eic_dev.h at 9637d726.
 * See LICENSE.txt for the BSD terms used here and the PCCL additions.
 *************************************************************************/

#ifndef _PCCLX_DEVICE_GIN_EIC_HW_H_
#define _PCCLX_DEVICE_GIN_EIC_HW_H_

#include <linux/types.h>
#include <stdint.h>

#define PCCLX_EIC_MAX_INLINE_DATA		96
#define PCCLX_EIC_MAX_SEND_SGE			8
#define PCCLX_EIC_CID_OFFSET			65536
#define PCCLX_EIC_EP_NUM			2
#define PCCLX_EIC_HW_ENABLE_SE			0x01
#define PCCLX_EIC_HW_DISABLE_CE			0x02
#define PCCLX_EIC_HW_ENABLE_FENCE		0x04
#define PCCLX_EIC_HW_FORCE_RX_PORT		0x08
#define PCCLX_EIC_HW_DISABLE_PATH0		0x10
#define PCCLX_EIC_HW_DISABLE_PATH1		0x20
#define PCCLX_EIC_HW_DISABLE_PATH2		0x40
#define PCCLX_EIC_HW_DISABLE_PATH3		0x80
#define PCCLX_EIC_OSN_ATOMIC_00			0x000a
#define PCCLX_EIC_OSN_ATOMIC_01			0x000b
#define PCCLX_EIC_SQE_FLAG_INLINE_DATA		1
#define PCCLX_EIC_SQE_FLAG_SGE			0

enum fic2_soe_wr_opcode {
	FIC2_SOE_WR_SEND,
	FIC2_SOE_WR_WRITE,
	FIC2_SOE_WR_SEND_WITH_IMM,
	FIC2_SOE_WR_WRITE_WITH_IMM,
	FIC2_SOE_WR_READ_WITH_DDM,
	FIC2_SOE_WR_READ,
	FIC2_SOE_WR_WRIRE_BARRIER = 0x9,
	FIC2_SOE_WR_COMP_AND_SWAP = 0xa,
	FIC2_SOE_WR_FETCH_ADD = 0xb,
	FIC2_SOE_WR_NOFETCH_ADD = 0xc,
};

enum {
	FIC2_SEND_WQE_BB	= 128,
	FIC2_SEND_WQE_SHIFT	= 7,
};

enum {
	FIC2_SEND_CQE_BB	= 64,
	FIC2_SEND_CQE_SHIFT	= 6,
};

enum {
	FIC2_RECV_WQE_BB	= 32,
	FIC2_RECV_WQE_SHIFT	= 5,
};

struct fic2_soe_reg {
	__be32 qpn;
	__be32 tail;
};
typedef struct fic2_soe_reg __attribute__((__aligned__(8))) fic2_soe_reg_t;

struct fic2_soe_hw_cqe {
	union {
		struct {
			__be32 status:8;
			__be32 qpid:24;
		};
		__be32 raw;
	};
	__be16 req_id;
	__u8 opcode;
	__u8 pcrc:1;
	__u8 sq_done:1;
	__u8 flag_rsv:6;

	union {
		__be32 pkt_total_len;
		__be32 sq_rsv0;
	};
	union {
		__be32 rq_imm;
		__be32 sq_rsv1;
	};
	union {
		__be32 rq_ts0;
		__be32 sq_ts0;
	};
	union {
		__be32 rq_ts1;
		__be32 sq_rsv2;
	};
	union {
		__be32 rq_ts2;
		__be32 sq_ts1;
	};

	__be32 own_rsv:8;
	__be32 local_cid:24; /* start from 0, not PCCLX_EIC_CID_OFFSET */
	__be32 pkt_psn;
	__be32 win_psn;
	__be32 msn;
	__be32 osn;
	__u8 padding[15];
	__u8 own;
} __attribute__((__packed__)); /* total 64 bytes*/

struct fic2_soe_hw_sq_sge {
	__be64 addr:48;
	__be64 key_lo:16;
	__be32 key_hi:1;
	__be32 len:31;
} __attribute__((__packed__));

struct fic2_soe_hw_rq_sge {
	__be64 addr:48;
	__be64 key_lo:16;
	__be32 key_hi:8;
	__be32 len:24;
} __attribute__((__packed__));

struct fic2_soe_hw_sqe {
	__u8 opcode;
	union {
		__u8 inline_len;
		__u8 sg_num;
	};
	__be16 req_id;
	__u32 ctrl : 1;		/* 0:SGL  1:inline data. */
	__u32 dscp_sel : 1;	/* sel dscp val. */
	__u32 rr : 1;		/* Round Robin */
	__u32 rsv : 4;
	__u32 osn_flag : 1;	/* osn flag, 1: wirte imm convert from write */
	__u32 local_cid : 24;
	__be64 remote_vir_addr : 48;
	__be64 osn : 16;
	__be32 remote_mr_key : 24;
	__be32 se : 8;
	union {
		__be32 msn;
		__be32 tnet_offset;
	};

	union {
		__be16 cmd_spec;
		__be16 ipsn;
		__be16 tnet_sport;
		__be16 tpb_sport;
	};
	__be32 imm_data;

	/* for debug */
	__be16 debug_order_id;

	union {
		__u8 data[PCCLX_EIC_MAX_INLINE_DATA];
		struct fic2_soe_hw_sq_sge sge[PCCLX_EIC_MAX_SEND_SGE];
		struct {
			__le16 sport;
		} tpb_req_head;
		union {
			uint32_t atomic_val;	/* use for fake fetch_and_add */
			struct {
				struct fic2_soe_hw_sq_sge loca;
				__u8 rsv[72];
				struct fic2_soe_hw_sq_sge resp;
			} sge_mode;
			struct {
				union {
					struct {
						__be32 comp;
						__be32 swap_and; /* swap or add vale */
					} atomic_4B;
					struct {
						__be64 comp;
						__be64 swap_and; /* swap or add vale */
					} atomic_8B;
					struct {
						__be64 comp1;
						__be64 comp2;
						__be64 swap_and1; /* swap or add vale */
						__be64 swap_and2; /* swap or add vale */
					} atomic_16B;
				} data;
				__u8 pad[52];
				struct fic2_soe_hw_sq_sge resp; /* local addr */
			} inline_mode;
		} atomic;
	};
} __attribute__((__packed__)); /* total 128 bytes*/

static_assert(sizeof(fic2_soe_hw_cqe) == FIC2_SEND_CQE_BB, "EIC CQE ABI");
static_assert(sizeof(fic2_soe_hw_sqe) == FIC2_SEND_WQE_BB, "EIC SQE ABI");

struct fic2_hw_recv_sge {
	__be64 addr;
	__u8 key_hi;
	__be16 key_lo;
} __attribute__((__packed__));

struct fic2_soe_hw_rqe {
	__be16 req_id;
	__u8 qp_crc;
	/* for debug. */
	__be16 debug_order_id;
	__u8 rsv[3];
	struct fic2_soe_hw_rq_sge sge[2];
} __attribute__((__packed__));


enum eic_soe_cqe_status {
	EIC_SOE_CQE_SUCCESS,
	EIC_SOE_CQE_SQ_NAK_0x61,	/* SOE NAK syndrome = 0x61 */
	EIC_SOE_CQE_SQ_NAK_0x62,
	EIC_SOE_CQE_SQ_NAK_0x63,
	EIC_SOE_CQE_SQ_NAK_0x64,
	EIC_SOE_CQE_SQ_NAK_0x65,
	EIC_SOE_CQE_EXTERN_READ_RESP_CTABLE_ERR,
	EIC_SOE_CQE_EXTERN_READ_RESP_MR_ERR,
	EIC_SOE_CQE_EXTERN_READ_RESP_RRETH_LEN_ERR,
	EIC_SOE_SCQE_RESPONSER_MR_ERR,
	EIC_SOE_SCQE_READ_SEND_REQUESTER_MR_ERR,
	EIC_SOE_CQE_SEND_CID_HW_ERR = 0x10,		/* sqe cid hw is invalid */
	EIC_SOE_CQE_SEND_CID_STATE_ERR = 0x20,		/* sqe cid state invalid */
	EIC_SOE_CQE_SEND_CID_STATE_HW_ERR = 0x30,	/* sqe cid both state and hw error */
	EIC_SOE_CQE_SEND_MR_ERR = 0x40,	/* hw EGF error */
	EIC_SOE_SCQE_WRITE_REQUESTER_MR_ERR = 0x41,
	EIC_SOE_CQE_SEND_FAIL_ERR = 0x50,	/* retrans failed */

	EIC_SOE_CQE_SQE_FIELD_ERR = 0x70,	/* sqe field validation fail */
	EIC_SOE_CQE_OBM_ECC_ERR = 0x71,		/* obm modules cache happen ecc error */

	EIC_SOE_CQE_RECV_LEN_ERR = 0x80,	/* rqe len is invalid */
	EIC_SOE_CQE_RECV_MR_ERR,		/* mr pa len is invalid */
	EIC_SOE_CQE_RECV_FRAG_ERR,		/* large message recv frag timeout */
	EIC_SOE_CQE_RECV_FRAG_FLUSH,		/* large message recv frag flush by ctable exception */
	EIC_SOE_CQE_RECV_ADDRESS_ALIGN_ERR,	/* rqe address is not 4 bytes aligned  */
	EIC_SOE_CQE_RECV_ORDER_ID_ERR,		/* rqe order id is invalid */

	EIC_SOE_RCQE_RESPONSER_MR_ERR = 0x86,
	EIC_SOE_RCQE_OBM_ECC_ERR = 0x87,	/* obm modules cache happen ecc error */
};

/* use send_flag [24,31]bit for solar */
enum eic_priv_send_flags {
	EIC_RR = 1 << 24,
	EIC_DISABLE_PATH0 = 1 << 25,
	EIC_DISABLE_PATH1 = 1 << 26,
	EIC_DISABLE_PATH2 = 1 << 27,
	EIC_DISABLE_PATH3 = 1 << 28,
};

enum fic2_soe_wc_opcode {
	FIC2_SOE_WC_SEND,
	FIC2_SOE_WC_WRITE,
	FIC2_SOE_WC_SEND_WITH_IMM,
	FIC2_SOE_WC_WRITE_WITH_IMM,
	FIC2_SOE_WC_READ_WITH_DDM,
	FIC2_SOE_WC_RECV,
	FIC2_SOE_WC_RECV_WITH_IMM,
	FIC2_SOE_WC_RECV_WRITE_WITH_IMM,
	FIC2_SOE_WC_READ,
	FIC2_SOE_WC_WRIRE_BARRIER = 0x9,
	FIC2_SOE_WC_COMP_AND_SWAP = 0xa,
	FIC2_SOE_WC_FETCH_ADD = 0xb ,
	FIC2_SOE_WC_NOFETCH_ADD = 0xc,
};

#endif // _PCCLX_DEVICE_GIN_EIC_HW_H_
