library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

-- ============================================================
-- GLOBAL FSM
-- ============================================================
-- Controls the complete QNN execution:
--
--   HL1  -> 128 neurons
--   HL2  -> 128 neurons
--   OUT  -> 10 neurons
--
-- Controls:
--   - MAC accumulation
--   - Bias addition
--   - ReLU
--   - Requantizer
--   - Layer switching
--   - Activation register loading
--   - Argmax start
--
-- Shared compute engine architecture
-- ============================================================

entity global_fsm is
    port (

        ------------------------------------------------------------
        -- Global
        ------------------------------------------------------------
        clk             : in  std_logic;
        rst             : in  std_logic;
        start           : in  std_logic;

        ------------------------------------------------------------
        -- Control outputs
        ------------------------------------------------------------
        clr_acc         : out std_logic;
        en_mac          : out std_logic;
        bias_en         : out std_logic;
        relu_en         : out std_logic;
        requant_en      : out std_logic;
        use_relu        : out std_logic;
        neuron_enable   : out std_logic_vector(127 downto 0);       

        ------------------------------------------------------------
        -- Layer/neuron selection
        ------------------------------------------------------------
        current_layer   : out integer range 0 to 3;
        neuron_idx      : out integer range 0 to 127;

        ------------------------------------------------------------
        -- Memory indexes
        ------------------------------------------------------------
        input_idx       : out integer range 0 to 783;

        ------------------------------------------------------------
        -- Activation register control
        ------------------------------------------------------------
        store_act       : out std_logic;

        ------------------------------------------------------------
        -- Argmax
        ------------------------------------------------------------
        argmax_start    : out std_logic;

        ------------------------------------------------------------
        -- Finished
        ------------------------------------------------------------
        done            : out std_logic
    );
end entity;

architecture rtl of global_fsm is

    ------------------------------------------------------------
    -- FSM states
    ------------------------------------------------------------
    type state_t is (

        IDLE,

        --------------------------------------------------------
        -- Hidden Layer 1
        --------------------------------------------------------
        HL1_MAC_WAIT,
        HL1_MAC,
        HL1_BIAS,
        HL1_RELU,
        HL1_REQUANT,
        HL1_STORE,

        --------------------------------------------------------
        -- Hidden Layer 2
        --------------------------------------------------------
        HL2_MAC_WAIT,
        HL2_MAC,
        HL2_BIAS,
        HL2_RELU,
        HL2_REQUANT,
        HL2_STORE,

        --------------------------------------------------------
        -- Output Layer
        --------------------------------------------------------
        OUT_MAC_WAIT,
        OUT_MAC,
        OUT_BIAS,
        OUT_REQUANT,

        --------------------------------------------------------
        -- Final stage
        --------------------------------------------------------
        ARGMAX,
        FINISHED
    );

    signal state : state_t;

    ------------------------------------------------------------
    -- Counters
    ------------------------------------------------------------
    signal mac_counter : integer range 0 to 783;
    signal neuron_counter : integer range 0 to 127;
    signal requant_counter : integer range 0 to 132;
    signal bias_valid : std_logic;
    signal argmax_counter : integer range 0 to 3;

    function one_hot_neuron(
        idx : integer;
        limit : integer
    ) return std_logic_vector is
        variable result : std_logic_vector(127 downto 0) := (others => '0');
    begin
        if idx < limit then
            result(idx) := '1';
        end if;

        return result;
    end function;

begin

    ------------------------------------------------------------
    -- Main FSM
    ------------------------------------------------------------
    process(clk)
    begin
        if rising_edge(clk) then

            if rst = '1' then

                state <= IDLE;
                mac_counter <= 0;
                neuron_counter <= 0;
                requant_counter <= 0;
                bias_valid <= '0';
                argmax_counter <= 0;
            else

                case state is

                    ------------------------------------------------
                    -- IDLE
                    ------------------------------------------------
                    when IDLE =>

                        mac_counter <= 0;
                        neuron_counter <= 0;
                        requant_counter <= 0;
                        bias_valid <= '0';

                        if start = '1' then
                            state <= HL1_MAC_WAIT;
                        end if;

                    ------------------------------------------------
                    -- HL1 MAC wait
                    ------------------------------------------------
                    when HL1_MAC_WAIT =>

                        state <= HL1_MAC;

                    ------------------------------------------------
                    -- HL1 MAC
                    ------------------------------------------------
                    when HL1_MAC =>

                        if mac_counter = 783 then
                            mac_counter <= 0;
                            state <= HL1_BIAS;
                        else
                            mac_counter <= mac_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- HL1 Bias
                    ------------------------------------------------
                    when HL1_BIAS =>

                        if bias_valid = '0' then
                            bias_valid <= '1';
                        elsif neuron_counter = 127 then
                            neuron_counter <= 0;
                            bias_valid <= '0';
                            state <= HL1_RELU;
                        else
                            neuron_counter <= neuron_counter + 1;
                            bias_valid <= '0';
                        end if;

                    ------------------------------------------------
                    -- HL1 ReLU
                    ------------------------------------------------
                    when HL1_RELU =>
                        state <= HL1_REQUANT;

                    ------------------------------------------------
                    -- HL1 Requant
                    ------------------------------------------------
                    when HL1_REQUANT =>

                        if requant_counter = 132 then
                            requant_counter <= 0;
                            state <= HL1_STORE;
                        else
                            requant_counter <= requant_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- HL1 Store activations
                    ------------------------------------------------
                    when HL1_STORE =>

                        mac_counter <= 0;
                        state <= HL2_MAC_WAIT;

                    ------------------------------------------------
                    -- HL2 MAC wait
                    ------------------------------------------------
                    when HL2_MAC_WAIT =>

                        state <= HL2_MAC;

                    ------------------------------------------------
                    -- HL2 MAC
                    ------------------------------------------------
                    when HL2_MAC =>

                        if mac_counter = 127 then
                            mac_counter <= 0;
                            state <= HL2_BIAS;
                        else
                            mac_counter <= mac_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- HL2 Bias
                    ------------------------------------------------
                    when HL2_BIAS =>

                        if bias_valid = '0' then
                            bias_valid <= '1';
                        elsif neuron_counter = 127 then
                            neuron_counter <= 0;
                            bias_valid <= '0';
                            state <= HL2_RELU;
                        else
                            neuron_counter <= neuron_counter + 1;
                            bias_valid <= '0';
                        end if;

                    ------------------------------------------------
                    -- HL2 ReLU
                    ------------------------------------------------
                    when HL2_RELU =>
                        state <= HL2_REQUANT;

                    ------------------------------------------------
                    -- HL2 Requant
                    ------------------------------------------------
                    when HL2_REQUANT =>

                        if requant_counter = 132 then
                            requant_counter <= 0;
                            state <= HL2_STORE;
                        else
                            requant_counter <= requant_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- HL2 Store activations
                    ------------------------------------------------
                    when HL2_STORE =>

                        mac_counter <= 0;
                        state <= OUT_MAC_WAIT;

                    ------------------------------------------------
                    -- Output MAC wait
                    ------------------------------------------------
                    when OUT_MAC_WAIT =>

                        state <= OUT_MAC;

                    ------------------------------------------------
                    -- Output layer MAC
                    ------------------------------------------------
                    when OUT_MAC =>

                        if mac_counter = 127 then
                            mac_counter <= 0;
                            state <= OUT_BIAS;
                        else
                            mac_counter <= mac_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- Output bias
                    ------------------------------------------------
                    when OUT_BIAS =>

                        if bias_valid = '0' then
                            bias_valid <= '1';
                        elsif neuron_counter = 9 then
                            neuron_counter <= 0;
                            bias_valid <= '0';
                            state <= OUT_REQUANT;
                        else
                            neuron_counter <= neuron_counter + 1;
                            bias_valid <= '0';
                        end if;

                    ------------------------------------------------
                    -- Output requant
                    ------------------------------------------------
                    when OUT_REQUANT =>

                        if requant_counter = 14 then
                            requant_counter <= 0;
                            state <= ARGMAX;
                        else
                            requant_counter <= requant_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- Argmax
                    ------------------------------------------------
                    when ARGMAX =>
                        if argmax_counter = 3   then
                            argmax_counter <= 0;
                            state <= FINISHED;
                        else
                            argmax_counter <= argmax_counter + 1;
                        end if;

                    ------------------------------------------------
                    -- FINISHED
                    ------------------------------------------------
                    when FINISHED =>
                        state <= IDLE;

                end case;

            end if;
        end if;
    end process;

    ------------------------------------------------------------
    -- Output control logic
    ------------------------------------------------------------
    clr_acc <= '1' when
        state = IDLE or
        state = HL1_STORE or
        state = HL2_STORE
        else '0';

    en_mac <= '1' when
        state = HL1_MAC or
        state = HL2_MAC or
        state = OUT_MAC
        else '0';

    bias_en <= '1' when
        (
            state = HL1_BIAS or
            state = HL2_BIAS or
            state = OUT_BIAS
        ) and bias_valid = '1'
        else '0';

    relu_en <= '1' when
        state = HL1_RELU or
        state = HL2_RELU
        else '0';
    
    use_relu <= '1' when
        state = HL1_MAC_WAIT or
        state = HL1_MAC or
        state = HL1_BIAS or
        state = HL1_RELU or
        state = HL1_REQUANT or
        state = HL1_STORE or
        state = HL2_MAC_WAIT or
        state = HL2_MAC or
        state = HL2_BIAS or
        state = HL2_RELU or
        state = HL2_REQUANT or
        state = HL2_STORE
        else '0';          

    requant_en <= '1' when
        state = HL1_REQUANT or
        state = HL2_REQUANT or
        state = OUT_REQUANT
        else '0';
    
    neuron_enable <=
        one_hot_neuron(neuron_counter, 128) when
        (state = HL1_BIAS or state = HL2_BIAS) and bias_valid = '1'
        else
        one_hot_neuron(neuron_counter, 10) when
        state = OUT_BIAS and bias_valid = '1'
        else
        (9 downto 0 => '1', 127 downto 10 => '0') when state = OUT_MAC or
        state = OUT_REQUANT
        else
        (others => '0') when state = OUT_BIAS
        else (others => '1');

    store_act <= '1' when
        state = HL1_STORE or
        state = HL2_STORE 
        else '0';

    argmax_start <= '1' when
        state = ARGMAX
        else '0';

    done <= '1' when
        state = FINISHED
        else '0';

    ------------------------------------------------------------
    -- Current layer encoding
    ------------------------------------------------------------
    current_layer <=

        1 when (
            state = HL1_MAC_WAIT or
            state = HL1_MAC or
            state = HL1_BIAS or
            state = HL1_RELU or
            state = HL1_REQUANT or
            state = HL1_STORE
        ) else

        2 when (
            state = HL2_MAC_WAIT or
            state = HL2_MAC or
            state = HL2_BIAS or
            state = HL2_RELU or
            state = HL2_REQUANT or
            state = HL2_STORE
        ) else

        3 when (
            state = OUT_MAC_WAIT or
            state = OUT_MAC or
            state = OUT_BIAS or
            state = OUT_REQUANT
        ) else

        0;

    ------------------------------------------------------------
    -- Current input index
    ------------------------------------------------------------
    input_idx <= mac_counter;
    neuron_idx <= neuron_counter;
end architecture;
