-- ============================================================
-- weight_rom.vhd
-- ============================================================
-- Clean FPGA-friendly INT8 ROM for QNN accelerators
--
-- Features:
--   - Synthesizable
--   - Quartus/Vivado friendly
--   - BRAM inference friendly
--   - Synchronous read
--   - One-cycle latency
--   - INT8 signed weights
--   - Simple integer-per-line .mem initialization
--
-- Execution model:
--
--   shared_addr
--        │
--        ├──► ROM0  ─► weight0 ─► MAC0
--        ├──► ROM1  ─► weight1 ─► MAC1
--        ├──► ROM2  ─► weight2 ─► MAC2
--        │
--        └──► ROM127 ─► weight127 ─► MAC127
--
-- All ROMs:
--   - receive same address
--   - output different weights
--   - operate in parallel
--
-- ============================================================

library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

use std.textio.all;

entity weight_rom is

    generic(

        MEM_FILE   : string ;
        DEPTH      : natural := 784;
        ADDR_WIDTH : natural := 10
    );

    port(

        clk      : in  std_logic;
        en       : in  std_logic;

        addr     : in  std_logic_vector(
                        ADDR_WIDTH-1 downto 0
                    );

        data_out : out signed(7 downto 0)
    );

end entity;

architecture rtl of weight_rom is

    ----------------------------------------------------------------
    -- ROM TYPE
    ----------------------------------------------------------------
    type mem_array_t is array(
        0 to DEPTH-1
    ) of signed(7 downto 0);

    ----------------------------------------------------------------
    -- MEMORY INITIALIZATION
    ----------------------------------------------------------------
    impure function init_from_file(
        filename : in string
    ) return mem_array_t is

        file mem_file : text;

        variable file_line : line;

        variable mem : mem_array_t :=
            (others => (others => '0'));

        variable value : integer;

        variable idx : integer := 0;

        variable status : file_open_status;

    begin

        ------------------------------------------------------------
        -- OPEN FILE
        ------------------------------------------------------------
        file_open(
            status,
            mem_file,
            filename,
            read_mode
        );

        ------------------------------------------------------------
        -- READ ALL LINES
        ------------------------------------------------------------
        if status = open_ok then

            while
                not endfile(mem_file)
                and idx < DEPTH
            loop

                readline(mem_file, file_line);

                read(file_line, value);

                mem(idx) := to_signed(value, 8);

                idx := idx + 1;

            end loop;

            file_close(mem_file);

            assert idx = DEPTH
                report "Weight ROM file has fewer entries than DEPTH: " & filename
                severity failure;

        else

            assert false
                report "Cannot open weight ROM file: " & filename
                severity failure;

        end if;

        return mem;

    end function;

    ----------------------------------------------------------------
    -- ROM STORAGE
    ----------------------------------------------------------------
    signal rom_data : mem_array_t :=
        init_from_file(MEM_FILE);

    ----------------------------------------------------------------
    -- REGISTERED OUTPUT
     
    signal data_reg : signed(7 downto 0);

begin

    ----------------------------------------------------------------
    -- SYNCHRONOUS READ
    ----------------------------------------------------------------
    process(clk)
    begin

        if rising_edge(clk) then

            if en = '1' then

                data_reg <= rom_data(
                    to_integer(unsigned(addr))
                );

            end if;

        end if;

    end process;

    ----------------------------------------------------------------
    -- OUTPUT
    ----------------------------------------------------------------
    data_out <= data_reg;

end architecture;
